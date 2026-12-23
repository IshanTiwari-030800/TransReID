#!/bin/bash
# Stage 2 on VeRi-776 from the padded re-aligned ViT-B/12 (transreid-encoder-distill/runs/veri_vit_b16_to_b12_e100_pad,
# test cosine 0.973 vs 0.939 unpadded): exactly the two unpadded B/12 runs of submit_veri_p12_post_distill.sh
# (veri_vit_base_p12_post_distill 80.5; veri_vit_base_p12_post_distill_sie_jpm_lr024_e150 82.3) plus MODEL.PAD_TO_PATCH
# True, so the input is zero-padded 256x256 -> 264x264 and the 22x22 grid of the padded encoder covers every pixel.
# Submitted held (-H): released once the CLIP-ReID VeRi-Wild runs and the VeRi-Wild re-aligned B/12 runs are done.
export RUN_GROUP=post_distill   # slurm/train.sh writes to runs/$RUN_GROUP/<run>
set -euo pipefail
cd /mnt/data/ishant/TransReID
D=/mnt/data/ishant/TransReID/runs/encoder_distill/veri_vit_b16_to_b12_e100_pad
[[ -f $D/vit_b12_distilled.pth ]] || { echo "missing $D/vit_b12_distilled.pth"; exit 1; }
ln -sf vit_b12_distilled.pth $D/vit_b12_realigned.pth
RUN=veri_vit_base_p12_post_distill_pad
mkdir -p runs/post_distill/$RUN
CHAIN=1 sbatch -H --job-name=pd-veri-p12-pad --gres=gpu:3 --cpus-per-task=24 --mem=128G --output=runs/post_distill/$RUN/slurm_%j.log \
  slurm/train.sh $RUN configs/VeRi/vit_base_p12.yml \
  SOLVER.MAX_EPOCHS 100 MODEL.DEVICE_ID "('0,1,2')" SOLVER.IMS_PER_BATCH 384 SOLVER.BASE_LR 0.048 MODEL.PAD_TO_PATCH True \
  MODEL.PRETRAIN_PATH $D/vit_b12_realigned.pth DATASETS.ROOT_DIR /mnt/data/ishant/datasets/VeRI-776/ \
  WANDB.PROJECT transreid-post-distill WANDB.CONTROL_MAP 0.805
RUN=veri_vit_base_p12_post_distill_pad_sie_jpm_lr024_e150
mkdir -p runs/post_distill/$RUN
CHAIN=1 sbatch -H --job-name=pd-veri-p12-pad-sj --gres=gpu:1 --cpus-per-task=8 --mem=64G --output=runs/post_distill/$RUN/slurm_%j.log \
  slurm/train.sh $RUN configs/VeRi/vit_base_p12.yml \
  SOLVER.MAX_EPOCHS 150 MODEL.DEVICE_ID "('0')" SOLVER.IMS_PER_BATCH 128 SOLVER.BASE_LR 0.024 MODEL.PAD_TO_PATCH True \
  MODEL.JPM True MODEL.RE_ARRANGE True MODEL.SHIFT_NUM 8 MODEL.SIE_CAMERA True MODEL.SIE_VIEW True MODEL.SIE_COE 3.0 \
  MODEL.PRETRAIN_PATH $D/vit_b12_realigned.pth DATASETS.ROOT_DIR /mnt/data/ishant/datasets/VeRI-776/ \
  WANDB.PROJECT transreid-post-distill WANDB.CONTROL_MAP 0.823 MODEL.GRAD_CHECKPOINT True
