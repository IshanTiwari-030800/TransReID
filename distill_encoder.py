"""Feature distillation of the TransReID ViT backbone: frozen ImageNet ViT-B/16 (teacher, TransReID default weights
jx_vit_base_p16_224) -> patch-interpolated ViT-B/8 or B/12 (student, --student_patch; init imagenet_vit{8,12}.pth) on
the training images of a ReID
dataset (no labels used). Recipe of /mnt/data/ishant/CLIP-encoder-distill/distill_clip_encoder.py; the student matches
the teacher's final feature, the CLS after the last norm (the feature TransReID builds on). Loss: (1 - cosine) + MSE.
Data/input settings come from a TransReID config (same train augmentation as TransReID training).
Output: <out>/vit_b<P>_distilled.pth, a ViT state dict in the layout of imagenet_vit<P>.pth, for MODEL.PRETRAIN_PATH.
Stage 2 is a normal train.py run with MODEL.PRETRAIN_PATH = that file.
    python distill_encoder.py --config_file configs/VeRi/vit_base_p8.yml --out <dir> [--epochs 100 ...] [KEY VALUE ...]
    torchrun --nproc_per_node=N distill_encoder.py ...   (DDP; --batch is the global batch)
    --probe K: run K training iterations, print peak memory and throughput per GPU, exit (no wandb/eval/checkpoints).
"""
import argparse
import math
import os
import sys
import time

TRANSREID_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TRANSREID_ROOT)
os.chdir(TRANSREID_ROOT)   # config paths are relative to it

import torch
import torch.nn.functional as F
import torchvision.transforms as T
from timm.data.random_erasing import RandomErasing
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from config import cfg
from datasets.make_dataloader import __factory as dataset_factory
from datasets.bases import ImageDataset
from model.backbones import vit_pytorch
from model.backbones.vit_pytorch import (vit_base_patch16_224_TransReID, vit_base_patch12_224_TransReID,
                                         vit_base_patch8_224_TransReID)
from utils.metrics import R1_mAP_eval

PW = '/mnt/data/ishant/pretrained_weights/'
ap = argparse.ArgumentParser()
ap.add_argument('--config_file', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--teacher_weight', default=PW + 'jx_vit_base_p16_224-80ecf9dd.pth')
ap.add_argument('--student_patch', type=int, default=8, choices=(8, 12))
ap.add_argument('--student_weight', default='')   # '' = imagenet_vit<student_patch>.pth
ap.add_argument('--pad_to_patch', type=int, default=0)   # 1 = zero-pad the student's input so its grid covers every pixel
ap.add_argument('--epochs', type=int, default=100)
ap.add_argument('--batch', type=int, default=960)   # global (split over the DDP ranks)
ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--lr_min', type=float, default=1e-6)
ap.add_argument('--warmup_epochs', type=int, default=5)
ap.add_argument('--weight_decay', type=float, default=0.05)
ap.add_argument('--eval_period', type=int, default=10)
ap.add_argument('--log_period', type=int, default=10)   # iterations
ap.add_argument('--workers', type=int, default=12)
ap.add_argument('--grad_checkpoint', type=int, default=1)
ap.add_argument('--sdpa', type=int, default=1)   # fused attention (same maths as the TransReID attention, which has no dropout here)
ap.add_argument('--wandb_project', default='transreid-encoder-distill')
ap.add_argument('--wandb_name', default='')
ap.add_argument('--wandb_id', default='')   # default: basename of --out
ap.add_argument('--probe', type=int, default=0)
# Extra unlabeled training images from other datasets, '<factory name>:<root>' (repeatable), e.g. veri:/mnt/data/ishant/
# datasets/VeRI-776/. They go through the same train transform (cfg INPUT size); eval stays on the main dataset's test set.
ap.add_argument('--extra_train', action='append', default=[])
ap.add_argument('opts', nargs=argparse.REMAINDER)
args = ap.parse_args()
args.student_weight = args.student_weight or PW + 'imagenet_vit{}.pth'.format(args.student_patch)

cfg.merge_from_file(args.config_file)
cfg.merge_from_list(args.opts)
cfg.freeze()
world = int(os.environ.get('WORLD_SIZE', 1))
local_rank = int(os.environ.get('LOCAL_RANK', 0))
if world > 1:
    # a hung collective aborts the run after 30 min (> rank 0's evaluation, ~2 min), so it can be resumed
    import datetime
    dist.init_process_group('nccl', timeout=datetime.timedelta(minutes=int(os.environ.get('DIST_TIMEOUT_MIN', 30))))
main_proc = local_rank == 0
torch.cuda.set_device(local_rank)
device = 'cuda:{}'.format(local_rank)
os.makedirs(args.out, exist_ok=True)
torch.manual_seed(cfg.SOLVER.SEED)
assert args.batch % world == 0


def log(msg):
    if not main_proc:
        return
    line = '{} {}'.format(time.strftime('%Y-%m-%d %H:%M:%S'), msg)
    print(line, flush=True)
    if not args.probe:
        with open(os.path.join(args.out, 'train_log.txt'), 'a') as f:
            f.write(line + '\n')


def barrier():
    if world > 1:
        dist.barrier()


# --- data: same transforms as datasets/make_dataloader.py ---
train_tf = T.Compose([
    T.Resize(cfg.INPUT.SIZE_TRAIN, interpolation=3),
    T.RandomHorizontalFlip(p=cfg.INPUT.PROB),
    T.Pad(cfg.INPUT.PADDING),
    T.RandomCrop(cfg.INPUT.SIZE_TRAIN),
    T.ToTensor(),
    T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
    RandomErasing(probability=cfg.INPUT.RE_PROB, mode='pixel', max_count=1, device='cpu'),
])
val_tf = T.Compose([
    T.Resize(cfg.INPUT.SIZE_TEST),
    T.ToTensor(),
    T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
])
dataset = dataset_factory[cfg.DATASETS.NAMES](root=cfg.DATASETS.ROOT_DIR)
train_items = list(dataset.train)
for spec in args.extra_train:
    name, root = spec.split(':', 1)
    train_items += dataset_factory[name](root=root, verbose=False).train
train_set = ImageDataset(train_items, train_tf)
sampler = DistributedSampler(train_set, shuffle=True, drop_last=True) if world > 1 else None
train_loader = DataLoader(train_set, batch_size=args.batch // world, shuffle=sampler is None, sampler=sampler, drop_last=True,
                          num_workers=args.workers, pin_memory=True, persistent_workers=True)
val_loader = DataLoader(ImageDataset(dataset.query + dataset.gallery, val_tf), batch_size=256, shuffle=False,
                        num_workers=args.workers)
num_query = len(dataset.query)




def sdpa_attention_forward(self, x):
    """vit_pytorch.Attention.forward with the softmax(q k^T * scale) v product done by F.scaled_dot_product_attention."""
    B, N, C = x.shape
    q, k, v = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
    x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.0, scale=self.scale)
    return self.proj_drop(self.proj(x.transpose(1, 2).reshape(B, N, C)))


if args.sdpa:
    vit_pytorch.Attention.forward = sdpa_attention_forward

# --- models: TransReID backbones, pos-embed resized to the ReID grid by load_param; no stochastic depth (as the CLIP
# student, which has none) ---
size = tuple(cfg.INPUT.SIZE_TRAIN)
# --pad_to_patch 1: the student sees the image zero-padded at the bottom / right up to the next multiple of its patch size
# (e.g. p12 at 256x128 -> 264x132, grid 21x10 -> 22x11), so its grid covers every pixel instead of dropping the last
# rows / columns. The padding is added after normalisation, so the padded pixels contribute nothing to the (linear) patch
# embedding: the edge tokens embed only their real pixels. The teacher keeps the unpadded image (its 16-px grid covers it).
pad_h, pad_w = ((-size[0]) % args.student_patch, (-size[1]) % args.student_patch) if args.pad_to_patch else (0, 0)
if pad_h or pad_w:
    assert tuple(cfg.INPUT.SIZE_TEST) == size, 'padding assumes SIZE_TEST == SIZE_TRAIN'


def student_in(img):
    return F.pad(img, (0, pad_w, 0, pad_h)) if pad_h or pad_w else img


teacher = vit_base_patch16_224_TransReID(img_size=size, stride_size=16, drop_path_rate=0.0)
teacher.load_param(args.teacher_weight)
teacher = teacher.to(device).eval()
for p in teacher.parameters():
    p.requires_grad_(False)
student_factory = {8: vit_base_patch8_224_TransReID, 12: vit_base_patch12_224_TransReID}[args.student_patch]
student = student_factory(img_size=(size[0] + pad_h, size[1] + pad_w), stride_size=args.student_patch, drop_path_rate=0.0)
student.load_param(args.student_weight)
student.grad_checkpoint = bool(args.grad_checkpoint)
student = student.to(device)
log('teacher {}x{} grid ({}), student {}x{} grid ({}); {} GPU(s), global batch {} ({} per GPU)'.format(
    teacher.patch_embed.num_y, teacher.patch_embed.num_x, args.teacher_weight, student.patch_embed.num_y,
    student.patch_embed.num_x, args.student_weight, world, args.batch, args.batch // world) +
    ('; student input zero-padded {} px bottom / {} px right'.format(pad_h, pad_w) if pad_h or pad_w else ''))
# The classifier head (fc) is not part of the feature: freeze it (before the DDP wrap), leave it out of the optimizer
# and of the saved weights.
for n, p in student.named_parameters():
    if n.startswith('fc.'):
        p.requires_grad_(False)
params = [(n, p) for n, p in student.named_parameters() if not n.startswith('fc.')]
student_ddp = DDP(student, device_ids=[local_rank]) if world > 1 else student
no_wd = ('pos_embed', 'cls_token')
decay = [p for n, p in params if p.ndim > 1 and n not in no_wd]
no_decay = [p for n, p in params if not (p.ndim > 1 and n not in no_wd)]
optimizer = torch.optim.AdamW([{'params': decay, 'weight_decay': args.weight_decay},
                               {'params': no_decay, 'weight_decay': 0.0}], lr=args.lr)
iters = len(train_loader)
total, warm = args.epochs * iters, args.warmup_epochs * iters


def lr_at(step):   # per-iteration linear warmup, then cosine to lr_min
    if step < warm:
        return args.lr * (step + 1) / warm
    return args.lr_min + 0.5 * (args.lr - args.lr_min) * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))


def feats(model, img):
    return model(img).float()   # CLS after the last norm


def distill_loss(s, t):
    terms = {'cls_cos': F.cosine_similarity(s, t, dim=-1).mean(), 'cls_mse': F.mse_loss(s, t)}
    return 1 - terms['cls_cos'] + terms['cls_mse'], terms


@torch.no_grad()
def evaluate(models):
    """Zero-shot ReID on query/gallery with the final CLS feature, and student-teacher cosine."""
    evs = {m: R1_mAP_eval(num_query, max_rank=50, feat_norm=True) for m in models}
    for ev in evs.values():
        ev.reset()
    cos, n = 0.0, 0
    for img, pid, camid, _, _ in val_loader:
        img = img.to(device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = {m: feats(model, student_in(img) if m == 'student' else img) for m, model in models.items()}
        for m in models:
            evs[m].update((out[m], list(pid.numpy()), list(camid.numpy())))
        if 'student' in out and 'teacher' in out:
            cos += F.cosine_similarity(out['student'], out['teacher'], dim=-1).sum().item()
        n += img.shape[0]
    res = {}
    for m, ev in evs.items():
        cmc, mAP = ev.compute()[:2]
        res['{}_mAP'.format(m)], res['{}_R1'.format(m)] = mAP, cmc[0]
    if n and 'student' in models and 'teacher' in models:
        res['test_cos'] = cos / n
    return res


if args.probe:
    student_ddp.train()
    it_loader = iter(train_loader)
    for i in range(args.probe):
        if i == 5:   # skip warm-up iterations
            torch.cuda.synchronize(); barrier(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
        img = next(it_loader)[0].to(device, non_blocking=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            with torch.no_grad():
                t = feats(teacher, img)
            s = feats(student_ddp, student_in(img))
        loss, _ = distill_loss(s, t)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize()
    dt = time.time() - t0
    print('PROBE rank {} per-GPU batch {}: peak reserved {:.1f} GB, allocated {:.1f} GB, {:.1f} img/s per GPU, {} it/epoch'.format(
        local_rank, args.batch // world, torch.cuda.max_memory_reserved() / 1024**3, torch.cuda.max_memory_allocated() / 1024**3,
        (args.probe - 5) * (args.batch // world) / dt, iters), flush=True)
    barrier()
    sys.exit(0)

import wandb
ckpt_path = os.path.join(args.out, 'checkpoint_latest.pth')
start_epoch, step = 1, 0
if os.path.exists(ckpt_path):
    ck = torch.load(ckpt_path, map_location='cpu')
    student.load_state_dict(ck['student'])
    optimizer.load_state_dict(ck['optimizer'])
    start_epoch, step = ck['epoch'] + 1, ck['step']
    log('resumed from epoch {}'.format(ck['epoch']))
run_id = os.path.basename(os.path.normpath(args.out))
if main_proc:
    wandb.init(project=args.wandb_project, name=args.wandb_name or run_id, id=args.wandb_id or run_id, resume='allow',
               dir=args.out, config=vars(args) | {'transreid_config': args.config_file, 'transreid_root': TRANSREID_ROOT,
                                                  'size': list(cfg.INPUT.SIZE_TRAIN), 'dataset': cfg.DATASETS.NAMES,
                                                  'n_train_images': len(train_items)})

if start_epoch == 1 and main_proc:
    student.eval()
    res = evaluate({'teacher': teacher, 'student': student})
    log('epoch 0 (before distillation): ' + ' '.join('{}={:.4f}'.format(k, v) for k, v in res.items()))
    wandb.log({'eval/' + k: v for k, v in res.items()} | {'epoch': 0}, step=0)
barrier()


def save_vit(path):
    """Student backbone in the layout of imagenet_vit<P>.pth (fp32, without the unused fc head)."""
    torch.save({k: v.detach().cpu() for k, v in student.state_dict().items() if not k.startswith('fc.')}, path)


for epoch in range(start_epoch, args.epochs + 1):
    if sampler is not None:
        sampler.set_epoch(epoch)
    student_ddp.train()
    t0, sums, cnt = time.time(), {}, 0
    for it, (img, _, _, _, _) in enumerate(train_loader):
        img = img.to(device, non_blocking=True)
        for g in optimizer.param_groups:
            g['lr'] = lr_at(step)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            with torch.no_grad():
                t = feats(teacher, img)
            s = feats(student_ddp, student_in(img))
        loss, terms = distill_loss(s, t)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        step += 1
        for k, v in dict(terms, loss=loss).items():
            sums[k] = sums.get(k, 0.0) + v.item()
        cnt += 1
        if (it + 1) % args.log_period == 0 or it + 1 == iters:
            avg = {k: v / cnt for k, v in sums.items()}
            log('Epoch[{}] It[{}/{}] '.format(epoch, it + 1, iters) +
                ' '.join('{}={:.4f}'.format(k, v) for k, v in avg.items()) + ' lr={:.2e}'.format(lr_at(step)))
            if main_proc:
                wandb.log({'train/' + k: v for k, v in avg.items()} | {'train/lr': lr_at(step), 'epoch': epoch}, step=step)
    dt = time.time() - t0
    log('Epoch {} done in {:.0f}s'.format(epoch, dt))
    if main_proc:
        wandb.log({'train/epoch_time_s': dt}, step=step)
        if epoch % args.eval_period == 0 or epoch == args.epochs:   # other ranks wait at the barrier
            student.eval()
            res = evaluate({'teacher': teacher, 'student': student})
            log('epoch {}: '.format(epoch) + ' '.join('{}={:.4f}'.format(k, v) for k, v in res.items()))
            wandb.log({'eval/' + k: v for k, v in res.items()} | {'epoch': epoch}, step=step)
            save_vit(os.path.join(args.out, 'vit_b{}_distilled.pth'.format(args.student_patch)))
        torch.save({'student': student.state_dict(), 'optimizer': optimizer.state_dict(), 'epoch': epoch, 'step': step},
                   ckpt_path)
    torch.cuda.empty_cache()
    barrier()

log('done.')
if main_proc:
    wandb.finish()
if world > 1:
    dist.destroy_process_group()
