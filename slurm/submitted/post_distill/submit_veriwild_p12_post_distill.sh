#!/bin/bash
# FOLLOW target of the VeRi-Wild B/16 -> B/12 encoder distillation: TransReID baseline (no SIE / JPM) on VeRi-Wild from
# the re-aligned ViT-B/12, recipe of the resized-ViT-B/12 control (/mnt/data/ishant/TransReID/runs/baseline/veriwild_vit_base_p12_ddp2,
# 80.71 small-split mAP: configs/VeriWild/vit_base_p12.yml, 100 epochs, 2 GPUs, batch 256, lr 0.032), as
# submit_veriwild_p8_post_distill.sh is for B/8. Loaded through a symlink without 'distilled' in its name (TransReID's
# load_param). Reference line = that control, 80.7.
export RUN_GROUP=post_distill   # slurm/train.sh writes to runs/$RUN_GROUP/<run>
set -euo pipefail
cd /mnt/data/ishant/TransReID
D=/mnt/data/ishant/TransReID/runs/encoder_distill/veriwild_vit_b16_to_b12_e14
[[ -f $D/vit_b12_distilled.pth ]] || { echo "missing $D/vit_b12_distilled.pth"; exit 1; }
ln -sf vit_b12_distilled.pth $D/vit_b12_realigned.pth
RUN=veriwild_vit_base_p12_post_distill
mkdir -p runs/post_distill/$RUN
CHAIN=1 sbatch --job-name=pd-vw-p12 --gres=gpu:2 --cpus-per-task=16 --mem=128G --output=runs/post_distill/$RUN/slurm_%j.log \
  slurm/train.sh $RUN configs/VeriWild/vit_base_p12.yml \
  SOLVER.MAX_EPOCHS 100 MODEL.DEVICE_ID "('0,1')" SOLVER.IMS_PER_BATCH 256 SOLVER.BASE_LR 0.032 \
  MODEL.PRETRAIN_PATH $D/vit_b12_realigned.pth DATASETS.ROOT_DIR /mnt/data/ishant/datasets/Veri-Wild/ \
  WANDB.PROJECT transreid-post-distill WANDB.CONTROL_MAP 0.807
# Re-aligned B/12 + SIE + JPM on VeRi-Wild, with the arguments of submit_veriwild_sie_jpm.sh (3 GPUs, batch 384, lr 0.048,
# camera SIE 3.0, JPM shift 8, 150 epochs like the re-aligned B/8 there).
RUN=veriwild_vit_base_p12_post_distill_sie_jpm_e150
mkdir -p runs/post_distill/$RUN
CHAIN=1 sbatch --job-name=pd-vw-p12-sj --gres=gpu:3 --cpus-per-task=24 --mem=160G --output=runs/post_distill/$RUN/slurm_%j.log \
  slurm/train.sh $RUN configs/VeriWild/vit_base_p12.yml \
  SOLVER.MAX_EPOCHS 150 MODEL.DEVICE_ID "('0,1,2')" SOLVER.IMS_PER_BATCH 384 SOLVER.BASE_LR 0.048 \
  MODEL.JPM True MODEL.RE_ARRANGE True MODEL.SHIFT_NUM 8 MODEL.SIE_CAMERA True MODEL.SIE_COE 3.0 \
  MODEL.PRETRAIN_PATH $D/vit_b12_realigned.pth DATASETS.ROOT_DIR /mnt/data/ishant/datasets/Veri-Wild/ \
  WANDB.PROJECT transreid-post-distill WANDB.CONTROL_MAP 0.855
