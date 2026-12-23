"""MSMT17 results table (final epoch and best evaluated epoch) for every MSMT17 TransReID / CLIP-ReID training run."""
import glob, os, re
rows = []
def parse(f):
    ev, cur = [], None
    for line in open(f, errors='ignore'):
        m = re.search(r'Validation Results - Epoch: ?(\d+)', line)
        if m: cur = {'ep': int(m.group(1))}; ev.append(cur); continue
        if cur is None: continue
        for k, pat in (('mAP', r'mAP: ([\d.]+)%'), ('R1', r'Rank-1\s*:([\d.]+)%'), ('R5', r'Rank-5\s*:([\d.]+)%'), ('R10', r'Rank-10\s*:([\d.]+)%')):
            m = re.search(pat, line)
            if m: cur[k] = float(m.group(1))
    return [e for e in ev if 'mAP' in e]
for d in sorted(glob.glob('/mnt/data/ishant/TransReID/runs/post_distill/msmt17_*') + glob.glob('/mnt/data/ishant/CLIP-ReID/runs/msmt17_*')):
    f = os.path.join(d, 'train_log.txt')
    if not os.path.isfile(f): continue
    ev = parse(f)
    if not ev: rows.append((os.path.basename(d), '-', '-', 'no evaluation yet')); continue
    last, best = ev[-1], max(ev, key=lambda e: e['mAP'])
    fmt = lambda e: f"{e['mAP']:.1f} / {e.get('R1', 0):.1f} / {e.get('R5', 0):.1f} / {e.get('R10', 0):.1f} (ep {e['ep']})"
    rows.append((os.path.basename(d), fmt(last), fmt(best), ''))
print('| Run | Final eval: mAP / R1 / R5 / R10 | Best eval | Note |\n|---|---|---|---|')
for r in rows: print('| ' + ' | '.join(r) + ' |')
print('\nReference lines (TransReID paper, ViT-B/16, MSMT17): baseline 61.0 mAP, TransReID (SIE+JPM) 64.9 mAP.')
