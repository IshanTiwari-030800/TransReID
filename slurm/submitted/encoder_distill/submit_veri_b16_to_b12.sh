#!/bin/bash
# Stage 1 on VeRi-776 for ViT-B/12: as submit_veri_b16_to_b8.sh (AdamW 1e-4, wd 0.05, warmup 5 + cosine, batch 960 on
# 3 GPUs, 100 epochs, (1 - cos) + MSE on the final CLS) with the patch-interpolated imagenet_vit12.pth student.
# When done, the launcher runs /mnt/data/ishant/TransReID/slurm/submitted/post_distill/submit_veri_p12_post_distill.sh.
set -euo pipefail
cd /mnt/data/ishant/TransReID
OUT=/mnt/data/ishant/TransReID/runs/encoder_distill/veri_vit_b16_to_b12_e100
mkdir -p $OUT
CHAIN=1 MIN_FREE_GB=40 FOLLOW=/mnt/data/ishant/TransReID/slurm/submitted/post_distill/submit_veri_p12_post_distill.sh \
  sbatch --job-name=ed-veri-b12 --gres=gpu:3 --cpus-per-task=24 --mem=128G --output=$OUT/slurm_%j.log \
  slurm/distill_encoder.sh configs/VeRi/vit_base_p12.yml --out $OUT --epochs 100 --batch 960 --student_patch 12 \
  DATASETS.ROOT_DIR /mnt/data/ishant/datasets/VeRI-776/
