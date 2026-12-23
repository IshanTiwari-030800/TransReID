#!/bin/bash
# Stage 1: encoder distillation on the VeRi-776 training images (no labels), frozen ImageNet ViT-B/16 (TransReID default
# jx weights) -> ViT-B/8 initialised from the patch-interpolated imagenet_vit8.pth. Recipe of the CLIP B/16 -> B/8 encoder
# distillation (/mnt/data/ishant/CLIP-ReID/runs/encoder_distill/veri_clip_b16_to_b8_e120): AdamW lr 1e-4, wd 0.05, 5 warmup
# epochs + cosine to 1e-6, global batch 960 on 3 GPUs, bf16, eval every 10; 100 epochs; loss (1 - cos) + MSE on the final
# CLS feature. Fused attention (F.scaled_dot_product_attention, same outputs, ~2.6x faster) + gradient checkpointing:
# ~29 GB per GPU. When done, the launcher runs stage 2 (/mnt/data/ishant/TransReID/slurm/submitted/post_distill/submit_veri_p8_post_distill.sh).
set -euo pipefail
cd /mnt/data/ishant/TransReID
OUT=/mnt/data/ishant/TransReID/runs/encoder_distill/veri_vit_b16_to_b8_e100
mkdir -p $OUT
CHAIN=1 MIN_FREE_GB=40 FOLLOW=/mnt/data/ishant/TransReID/slurm/submitted/post_distill/submit_veri_p8_post_distill.sh \
  sbatch --job-name=ed-veri-b8 --gres=gpu:3 --cpus-per-task=24 --mem=128G --output=$OUT/slurm_%j.log \
  slurm/distill_encoder.sh configs/VeRi/vit_base_p8.yml --out $OUT --epochs 100 --batch 960 \
  DATASETS.ROOT_DIR /mnt/data/ishant/datasets/VeRI-776/
