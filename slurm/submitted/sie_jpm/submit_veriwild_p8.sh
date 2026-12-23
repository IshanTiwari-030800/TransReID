#!/bin/bash
# VeRi-Wild TransReID ViT-B/8 (non-overlapping, 32x32 tokens) + SIE (camera; VeRi-Wild has no viewpoint labels) + JPM,
# on 3 GPUs (DDP). Recipe of the VeRi-Wild ViT-B/8 control (/mnt/data/ishant/TransReID/runs/baseline/veriwild_vit_base_p8_ddp2:
# 100 epochs, SGD, ImageNet ViT-B/8, grad checkpointing, eval on the small test split every 10 epochs) with global batch
# 384 and lr 0.048 (linear scaling from 0.016 @ 128; the old control used 256 / 0.032), as the stride-14 B/16 sibling
# (submit_veriwild_s14.sh). SIE / JPM settings as the other runs (SIE_COE 3.0, SHIFT_NUM 8, RE_ARRANGE); gradient-norm
# logging on. Reference line (eval/control_mAP) = the old ViT-B/8 control without SIE / JPM, 82.5 mAP (small split).
export RUN_GROUP=sie_jpm   # slurm/train.sh writes to runs/$RUN_GROUP/<run>
set -euo pipefail
cd /mnt/data/ishant/TransReID
RUN=veriwild_vit_base_p8_sie_jpm
mkdir -p runs/sie_jpm/$RUN
CHAIN=1 sbatch --job-name=sj-vw-p8 --gres=gpu:3 --cpus-per-task=24 --mem=128G --output=runs/sie_jpm/$RUN/slurm_%j.log \
  slurm/train.sh $RUN configs/VeriWild/vit_base_p8.yml \
  SOLVER.MAX_EPOCHS 100 MODEL.DEVICE_ID "('0,1,2')" SOLVER.IMS_PER_BATCH 384 SOLVER.BASE_LR 0.048 \
  MODEL.JPM True MODEL.RE_ARRANGE True MODEL.SHIFT_NUM 8 MODEL.SIE_CAMERA True MODEL.SIE_COE 3.0 \
  DATASETS.ROOT_DIR /mnt/data/ishant/datasets/Veri-Wild/ WANDB.PROJECT transreid-jpm-sie WANDB.CONTROL_MAP 0.825 \
  WANDB.LOG_GRADS True
