#!/bin/bash
# Does stage 1 have to be fit on the target dataset? VeRi-776 TransReID baseline from the p8 encoder distilled on the
# *Market-1501* training images (/mnt/data/ishant/TransReID/runs/encoder_distill/market_vit_b16_to_b8_e100), with its
# 32x16 position-embedding grid bilinearly resized to VeRi's 32x32 (resize_pos_grid.py; TransReID's loader only resizes
# square grids). Recipe of the VeRi post-distill baseline (submit_veri_p8_post_distill.sh: 100 epochs, SGD, 3 GPUs,
# batch 384, lr 0.048, default seed, eval every 10). Reference line = that run, 81.4 mAP.
export RUN_GROUP=post_distill   # slurm/train.sh writes to runs/$RUN_GROUP/<run>
set -euo pipefail
cd /mnt/data/ishant/TransReID
RUN=veri_vit_base_p8_post_distill_marketfit
W=/mnt/data/ishant/TransReID/runs/encoder_distill/market_vit_b16_to_b8_e100/vit_b8_distilled_pos32x32.pth
[[ -f "$W" ]] || { echo "missing $W"; exit 1; }
mkdir -p runs/post_distill/$RUN
CHAIN=1 sbatch --job-name=pd-veri-mfit --gres=gpu:3 --cpus-per-task=24 --mem=128G --output=runs/post_distill/$RUN/slurm_%j.log \
  slurm/train.sh $RUN configs/VeRi/vit_base_p8.yml \
  SOLVER.MAX_EPOCHS 100 MODEL.DEVICE_ID "('0,1,2')" SOLVER.IMS_PER_BATCH 384 SOLVER.BASE_LR 0.048 \
  MODEL.PRETRAIN_PATH "$W" DATASETS.ROOT_DIR /mnt/data/ishant/datasets/VeRI-776/ \
  WANDB.PROJECT transreid-post-distill WANDB.CONTROL_MAP 0.814
