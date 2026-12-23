#!/bin/bash
# VeRi-Wild control: TransReID ViT-B/16, overlapping patches (stride 14, 18x18 tokens) + SIE (camera; VeRi-Wild has no
# viewpoint labels) + JPM, on 3 GPUs (DDP). Recipe of the VeRi-Wild ViT-B/16 control
# (/mnt/data/ishant/TransReID/runs/baseline/veriwild_vit_base_p16_control_ddp2: 100 epochs, SGD, ImageNet ViT-B/16, seed 1234,
# eval on the small test split every 10 epochs) with global batch 384 and lr 0.048 (linear scaling from 0.016 @ 128;
# the old control used 256 / 0.032). SIE / JPM settings as the VeRi-776 runs (SIE_COE 3.0, SHIFT_NUM 8, RE_ARRANGE).
# Reference line (eval/control_mAP) = the old ViT-B/16 control without SIE / JPM, 79.2 mAP (small split).
export RUN_GROUP=sie_jpm   # slurm/train.sh writes to runs/$RUN_GROUP/<run>
set -euo pipefail
cd /mnt/data/ishant/TransReID
RUN=veriwild_vit_base_p16_s14_sie_jpm
mkdir -p runs/sie_jpm/$RUN
CHAIN=1 sbatch --job-name=sj-vw-s14 --gres=gpu:3 --cpus-per-task=24 --mem=128G --output=runs/sie_jpm/$RUN/slurm_%j.log \
  slurm/train.sh $RUN configs/VeriWild/vit_base_p16_control.yml \
  SOLVER.MAX_EPOCHS 100 MODEL.DEVICE_ID "('0,1,2')" SOLVER.IMS_PER_BATCH 384 SOLVER.BASE_LR 0.048 \
  MODEL.STRIDE_SIZE "[14, 14]" MODEL.JPM True MODEL.RE_ARRANGE True MODEL.SHIFT_NUM 8 MODEL.SIE_CAMERA True MODEL.SIE_COE 3.0 \
  DATASETS.ROOT_DIR /mnt/data/ishant/datasets/Veri-Wild/ WANDB.PROJECT transreid-jpm-sie WANDB.CONTROL_MAP 0.792
