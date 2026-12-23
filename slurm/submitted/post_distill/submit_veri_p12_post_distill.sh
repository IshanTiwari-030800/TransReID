#!/bin/bash
# FOLLOW target of the VeRi-776 B/16 -> B/12 encoder distillation: TransReID baseline (no SIE / JPM) from the re-aligned
# ViT-B/12, recipe of veri_vit_base_p8_post_distill (3 GPUs, batch 384, lr 0.048, 100 epochs). Loaded through a symlink
# without 'distilled' in its name (TransReID's load_param treats such files as DeiT checkpoints). Line = re-aligned B/8, 81.4.
export RUN_GROUP=post_distill   # slurm/train.sh writes to runs/$RUN_GROUP/<run>
set -euo pipefail
cd /mnt/data/ishant/TransReID
D=/mnt/data/ishant/TransReID/runs/encoder_distill/veri_vit_b16_to_b12_e100
[[ -f $D/vit_b12_distilled.pth ]] || { echo "missing $D/vit_b12_distilled.pth"; exit 1; }
ln -sf vit_b12_distilled.pth $D/vit_b12_realigned.pth
RUN=veri_vit_base_p12_post_distill
mkdir -p runs/post_distill/$RUN
CHAIN=1 sbatch --job-name=pd-veri-p12 --gres=gpu:3 --cpus-per-task=24 --mem=128G --output=runs/post_distill/$RUN/slurm_%j.log \
  slurm/train.sh $RUN configs/VeRi/vit_base_p12.yml \
  SOLVER.MAX_EPOCHS 100 MODEL.DEVICE_ID "('0,1,2')" SOLVER.IMS_PER_BATCH 384 SOLVER.BASE_LR 0.048 \
  MODEL.PRETRAIN_PATH $D/vit_b12_realigned.pth DATASETS.ROOT_DIR /mnt/data/ishant/datasets/VeRI-776/ \
  WANDB.PROJECT transreid-post-distill WANDB.CONTROL_MAP 0.814
# The same VeRi-re-aligned B/12 on Market-1501 (a fair B/12 comparator for the Market stride-12 control; the Market B/12
# stage 1 only reached cosine 0.85): recipe of market_post_distill.sh (2 GPUs, batch 256, lr 0.032, 100 epochs, seed 42).
# Its square 21x21 position grid is resized to Market's 21x10 by the loader (hence the symlink name).
RUN=market_vit_base_p12_post_distill_verifit
mkdir -p runs/post_distill/$RUN
CHAIN=1 sbatch --job-name=pd-mkt-p12-vf --gres=gpu:2 --cpus-per-task=16 --mem=96G --output=runs/post_distill/$RUN/slurm_%j.log \
  slurm/train.sh $RUN configs/Market/vit_base_p12.yml \
  SOLVER.MAX_EPOCHS 100 MODEL.DEVICE_ID "('0,1')" SOLVER.IMS_PER_BATCH 256 SOLVER.BASE_LR 0.032 SOLVER.SEED 42 \
  MODEL.PRETRAIN_PATH $D/vit_b12_realigned.pth DATASETS.ROOT_DIR /mnt/data/ishant/datasets/ \
  WANDB.PROJECT transreid-post-distill WANDB.CONTROL_MAP 0.882
# Re-aligned B/12 + SIE + JPM on VeRi-776 with exactly the arguments of the 83.2 B/8 run and of the stride controls in
# submit_veri_stride_sie_jpm.sh (1 GPU, batch 128, lr 0.024, 150 epochs, camera + viewpoint SIE 3.0, JPM shift 8).
RUN=veri_vit_base_p12_post_distill_sie_jpm_lr024_e150
mkdir -p runs/post_distill/$RUN
CHAIN=1 sbatch --job-name=pd-veri-p12-sj --gres=gpu:1 --cpus-per-task=8 --mem=64G --output=runs/post_distill/$RUN/slurm_%j.log \
  slurm/train.sh $RUN configs/VeRi/vit_base_p12.yml \
  SOLVER.MAX_EPOCHS 150 MODEL.DEVICE_ID "('0')" SOLVER.IMS_PER_BATCH 128 SOLVER.BASE_LR 0.024 \
  MODEL.JPM True MODEL.RE_ARRANGE True MODEL.SHIFT_NUM 8 MODEL.SIE_CAMERA True MODEL.SIE_VIEW True MODEL.SIE_COE 3.0 \
  MODEL.PRETRAIN_PATH $D/vit_b12_realigned.pth DATASETS.ROOT_DIR /mnt/data/ishant/datasets/VeRI-776/ \
  WANDB.PROJECT transreid-post-distill WANDB.CONTROL_MAP 0.832 MODEL.GRAD_CHECKPOINT True
