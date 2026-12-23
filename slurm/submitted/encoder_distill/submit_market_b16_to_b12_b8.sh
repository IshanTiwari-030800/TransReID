#!/bin/bash
# Stage 1 on Market-1501: encoder distillation on the Market training images (no labels), frozen ImageNet ViT-B/16
# (TransReID default jx weights) -> ViT-B/12 and ViT-B/8 initialised from the patch-interpolated imagenet_vit{12,8}.pth.
# Recipe of the VeRi run (submit_veri_b16_to_b8.sh: AdamW lr 1e-4, wd 0.05, 5 warmup epochs + cosine to 1e-6, bf16, eval
# every 10, (1 - cos) + MSE on the final CLS, fused attention + gradient checkpointing, 100 epochs) with the global batch
# of the Market CLIP encoder distillations, 384. p8 on 2 GPUs, p12 on 1 GPU. When each is done, its launcher runs
# stage 2 (/mnt/data/ishant/TransReID/submit_market_p<P>_post_distill.sh: baseline, then SIE + JPM).
set -euo pipefail
cd /mnt/data/ishant/TransReID
sub() {  # sub <P> <GPUs>
  local P=$1 N=$2 OUT=/mnt/data/ishant/TransReID/runs/encoder_distill/market_vit_b16_to_b$1_e100
  mkdir -p $OUT
  CHAIN=1 MIN_FREE_GB=40 FOLLOW=/mnt/data/ishant/TransReID/submit_market_p${P}_post_distill.sh \
    sbatch --job-name=ed-mkt-b$P --gres=gpu:$N --cpus-per-task=$((8 * N + 4)) --mem=96G --output=$OUT/slurm_%j.log \
    slurm/distill_encoder.sh configs/Market/vit_base_p$P.yml --out $OUT --epochs 100 --batch 384 --student_patch $P --workers 8 \
    DATASETS.ROOT_DIR /mnt/data/ishant/datasets/
}
sub 8 2
sub 12 1
