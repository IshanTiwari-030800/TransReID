"""Evaluate trained VeRi-Wild models on the small / medium / large test splits (3000 / 5000 / 10000 IDs).
The large split is the full test set (all 138,517 test images); the small and medium splits are subsets of it, so features
are extracted once on the large split and each split is scored from them. Scoring is the same as in training
(fp16 autocast, TEST.FEAT_NORM, euclidean distance, R1_mAP_eval, no re-ranking).
    python tools/eval_veriwild_splits.py --label vit_b16 --config <config / train_log.txt> --weights <pth> --out <dir>
    python tools/eval_veriwild_splits.py --summarize <dir>        # results.md from <dir>/*.json
"""
import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader

SPLITS = (3000, 5000, 10000)
NAMES = {3000: 'small', 5000: 'medium', 10000: 'large'}


def load_cfg(path, base):
    """A config .yml / dumped config.yaml, or a TransReID train_log.txt (its last 'Running with config:' dump).
    Keys this checkout's cfg doesn't have are dropped (same as the inference benchmark skill)."""
    import yaml
    from yacs.config import CfgNode as CN
    text = open(path).read()
    if path.endswith('.txt'):
        keep = []
        for line in text.split('Running with config:')[-1].split('\n')[1:]:
            if line.strip() and not line.startswith(' ') and not line.rstrip().endswith(':') and ' INFO' in line:
                break
            keep.append(line)
        text = '\n'.join(keep)
    d = yaml.safe_load(text)

    def prune(node, ref):
        for k in list(node):
            if k not in ref:
                del node[k]
            elif isinstance(node[k], dict):
                prune(node[k], ref[k])
            elif isinstance(ref[k], str):
                node[k] = repr(str(node[k]))       # yacs literal_evals strings on merge; keep str keys str
    prune(d, base)
    return CN(d)


def run(args):
    from config import default_cfg
    from model import make_model
    from datasets.bases import ImageDataset
    from datasets.make_dataloader import val_collate_fn
    from datasets.veriwild import VeriWild
    from utils.metrics import R1_mAP_eval

    cfg = default_cfg()
    cfg.defrost()
    cfg.merge_from_other_cfg(load_cfg(args.config, default_cfg()))
    cfg.MODEL.PRETRAIN_CHOICE = 'none'           # weights come from the trained checkpoint
    device = torch.device('cuda:0')
    sd = torch.load(args.weights, map_location='cpu')
    sd = {k.replace('module.', ''): v for k, v in sd.items()}
    # SIE models (e.g. runs/sie_jpm): size the camera embedding from the checkpoint (VeRi-Wild has no views).
    cams = sd['base.sie_embed'].shape[0] if 'base.sie_embed' in sd else 0
    model = make_model(cfg, num_class=sd['classifier.weight'].shape[0], camera_num=cams, view_num=0)
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()

    t0 = time.time()
    large = VeriWild(root=args.root, test_size=10000, verbose=False)
    items = large.query + large.gallery
    tf = T.Compose([T.Resize(cfg.INPUT.SIZE_TEST), T.ToTensor(), T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD)])
    loader = DataLoader(ImageDataset(items, tf), batch_size=256, shuffle=False, num_workers=args.workers,
                        collate_fn=val_collate_fn, pin_memory=True)
    feats = []
    with torch.no_grad():
        for i, (img, vid, camid, camids, target_view, _) in enumerate(loader):
            with torch.cuda.amp.autocast(enabled=True):
                feats.append(model(img.to(device), cam_label=camids.to(device), view_label=target_view.to(device)).float().cpu())
            if i % 50 == 0:
                print('[%s] features %d / %d (%.0fs)' % (args.label, i * 256, len(items), time.time() - t0), flush=True)
    feats = torch.cat(feats)
    index = {it[0]: i for i, it in enumerate(items)}
    print('[%s] features done: %s in %.0fs' % (args.label, tuple(feats.shape), time.time() - t0), flush=True)

    res = dict(label=args.label, config=args.config, weights=args.weights, type=cfg.MODEL.TRANSFORMER_TYPE, splits={})
    for n in SPLITS:
        ds = large if n == 10000 else VeriWild(root=args.root, test_size=n, verbose=False)
        sub = ds.query + ds.gallery
        ev = R1_mAP_eval(len(ds.query), max_rank=50, feat_norm=cfg.TEST.FEAT_NORM)
        ev.reset()
        ev.update((feats[[index[it[0]] for it in sub]], [it[1] for it in sub], [it[2] for it in sub]))
        cmc, mAP, *_ = ev.compute()
        res['splits'][NAMES[n]] = dict(ids=n, query=len(ds.query), gallery=len(ds.gallery), mAP=float(100 * mAP),
                                       rank1=float(100 * cmc[0]), rank5=float(100 * cmc[4]), rank10=float(100 * cmc[9]))
        print('[%s] %s: %s (%.0fs)' % (args.label, NAMES[n], json.dumps(res['splits'][NAMES[n]]), time.time() - t0), flush=True)
        del ev, cmc
    json.dump(res, open(os.path.join(args.out, args.label + '.json'), 'w'), indent=1)


def summarize(out):
    rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(out, '*.json')))]
    order = ['vit_b16', 'vit_b12', 'vit_b8']
    rows.sort(key=lambda r: order.index(r['label']) if r['label'] in order else len(order))
    hdr = ['small (3k IDs)', 'medium (5k IDs)', 'large = full test set (10k IDs)']
    md = ['# VeRi-Wild test splits', '',
          'Same scoring as training (fp16, feature norm, euclidean, no re-ranking). Small / medium are subsets of large; '
          'large is the full test set (10,000 query / 128,517 gallery).', '',
          '| model | ' + ' | '.join('%s mAP / R1 / R5 / R10' % h for h in hdr) + ' |', '|---|' + '---|' * len(hdr)]
    for r in rows:
        md.append('| %s | ' % r['label'] + ' | '.join('%.2f / %.2f / %.2f / %.2f' % tuple(r['splits'][s][k] for k in ('mAP', 'rank1', 'rank5', 'rank10'))
                                                    for s in ('small', 'medium', 'large')) + ' |')
    open(os.path.join(out, 'results.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--label')
    ap.add_argument('--config')
    ap.add_argument('--weights')
    ap.add_argument('--out')
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--root', default='/mnt/data/ishant/datasets/Veri-Wild/',
                    help='same data for every model (the baselines\' logged ROOT_DIR predates the current veriwild.py path)')
    ap.add_argument('--summarize')
    a = ap.parse_args()
    summarize(a.summarize) if a.summarize else run(a)
