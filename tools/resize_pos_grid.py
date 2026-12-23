"""Write a copy of a distilled ViT state dict with its position-embedding grid bilinearly resized to another grid
(TransReID's load_param assumes a square source grid, so a 32x16 Market grid can't be loaded into a 256x256 model).
    python resize_pos_grid.py <in.pth> <out.pth> <old_h> <old_w> <new_h> <new_w>"""
import sys
import torch
import torch.nn.functional as F
src, dst, oh, ow, nh, nw = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:])
sd = torch.load(src, map_location='cpu')
pe = sd['pos_embed']
assert pe.shape[1] == 1 + oh * ow, (pe.shape, oh, ow)
grid = pe[0, 1:].reshape(1, oh, ow, -1).permute(0, 3, 1, 2)
grid = F.interpolate(grid, size=(nh, nw), mode='bilinear').permute(0, 2, 3, 1).reshape(1, nh * nw, -1)
sd['pos_embed'] = torch.cat([pe[:, :1], grid], dim=1)
torch.save(sd, dst)
print('pos_embed {} -> {}: {}'.format(tuple(pe.shape), tuple(sd['pos_embed'].shape), dst))
