#!/bin/bash
# Stage 1 on VeRi-Wild (277k training images) for ViT-B/8: as submit_veri_b16_to_b8.sh (AdamW 1e-4, wd 0.05, warmup +
# cosine, batch 960 on 3 GPUs, (1 - cos) + MSE on the final CLS) but 14 epochs = ~4.0k steps, the step count of the
# VeRi-776 stage 1 (100 epochs x 39 steps = 3.9k); 100 epochs would take ~2 days. Warmup 1 epoch (288 steps; VeRi-776's
# 5 epochs = 195 steps). When done, the launcher runs /mnt/data/ishant/TransReID/slurm/submitted/post_distill/submit_veriwild_p8_post_distill.sh.
set -euo pipefail
cd /mnt/data/ishant/TransReID
OUT=/mnt/data/ishant/TransReID/runs/encoder_distill/veriwild_vit_b16_to_b8_e14
mkdir -p $OUT
CHAIN=1 MIN_FREE_GB=40 FOLLOW=/mnt/data/ishant/TransReID/slurm/submitted/post_distill/submit_veriwild_p8_post_distill.sh \
  sbatch --job-name=ed-vw-b8 --gres=gpu:3 --cpus-per-task=24 --mem=160G --output=$OUT/slurm_%j.log \
  slurm/distill_encoder.sh configs/VeriWild/vit_base_p8.yml --out $OUT --epochs 14 --warmup_epochs 1 --eval_period 7 --batch 960 \
  DATASETS.ROOT_DIR /mnt/data/ishant/datasets/Veri-Wild/
