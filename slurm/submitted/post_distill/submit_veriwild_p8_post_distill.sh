#!/bin/bash
# FOLLOW target of the VeRi-Wild B/16 -> B/8 encoder distillation: TransReID baseline (no SIE / JPM) on VeRi-Wild from
# the re-aligned ViT-B/8, recipe of the resized-ViT-B/8 control (/mnt/data/ishant/TransReID/runs/baseline/veriwild_vit_base_p8_ddp2,
# 82.49 small-split mAP: configs/VeriWild/vit_base_p8.yml, 100 epochs, 2 GPUs, batch 256, lr 0.032). Loaded through a
# symlink without 'distilled' in its name (TransReID's load_param). Reference line = that control, 82.5.
export RUN_GROUP=post_distill   # slurm/train.sh writes to runs/$RUN_GROUP/<run>
set -euo pipefail
cd /mnt/data/ishant/TransReID
D=/mnt/data/ishant/TransReID/runs/encoder_distill/veriwild_vit_b16_to_b8_e14
[[ -f $D/vit_b8_distilled.pth ]] || { echo "missing $D/vit_b8_distilled.pth"; exit 1; }
ln -sf vit_b8_distilled.pth $D/vit_b8_realigned.pth
RUN=veriwild_vit_base_p8_post_distill
mkdir -p runs/post_distill/$RUN
CHAIN=1 sbatch --job-name=pd-vw-p8 --gres=gpu:2 --cpus-per-task=16 --mem=128G --output=runs/post_distill/$RUN/slurm_%j.log \
  slurm/train.sh $RUN configs/VeriWild/vit_base_p8.yml \
  SOLVER.MAX_EPOCHS 100 MODEL.DEVICE_ID "('0,1')" SOLVER.IMS_PER_BATCH 256 SOLVER.BASE_LR 0.032 \
  MODEL.PRETRAIN_PATH $D/vit_b8_realigned.pth DATASETS.ROOT_DIR /mnt/data/ishant/datasets/Veri-Wild/ \
  WANDB.PROJECT transreid-post-distill WANDB.CONTROL_MAP 0.825
