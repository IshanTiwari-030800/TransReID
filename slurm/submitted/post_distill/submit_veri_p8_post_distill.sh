#!/bin/bash
# Stage 2: TransReID baseline (no SIE / JPM) on VeRi-776, ViT-B/8 initialised from the stage-1 encoder distillation
# (frozen ImageNet ViT-B/16 -> patch-interpolated ViT-B/8, /mnt/data/ishant/TransReID/runs/encoder_distill/
# veri_vit_b16_to_b8_e100/vit_b8_distilled.pth) instead of imagenet_vit8.pth. Recipe of the VeRi-776 ViT-B/8 baseline
# (/mnt/data/ishant/TransReID/runs/baseline/veri_vit_base_p8: configs/VeRi/vit_base_p8.yml, 100 epochs, SGD, eval every 10) on
# 3 GPUs (DDP) with global batch 384 and lr 0.048 (linear scaling from 0.016 @ 128). Reference line in the eval/mAP chart
# (eval/control_mAP) = that baseline, 80.0 mAP. Submitted by the stage-1 launcher (FOLLOW) when the distillation is done.
export RUN_GROUP=post_distill   # slurm/train.sh writes to runs/$RUN_GROUP/<run>
set -euo pipefail
cd /mnt/data/ishant/TransReID
RUN=veri_vit_base_p8_post_distill
W=/mnt/data/ishant/TransReID/runs/encoder_distill/veri_vit_b16_to_b8_e100/vit_b8_distilled.pth
[[ -f "$W" ]] || { echo "missing $W"; exit 1; }
mkdir -p runs/post_distill/$RUN
CHAIN=1 sbatch --job-name=pd-veri-p8 --gres=gpu:3 --cpus-per-task=24 --mem=128G --output=runs/post_distill/$RUN/slurm_%j.log \
  slurm/train.sh $RUN configs/VeRi/vit_base_p8.yml \
  SOLVER.MAX_EPOCHS 100 MODEL.DEVICE_ID "('0,1,2')" SOLVER.IMS_PER_BATCH 384 SOLVER.BASE_LR 0.048 \
  MODEL.PRETRAIN_PATH "$W" DATASETS.ROOT_DIR /mnt/data/ishant/datasets/VeRI-776/ \
  WANDB.PROJECT transreid-post-distill WANDB.CONTROL_MAP 0.800
