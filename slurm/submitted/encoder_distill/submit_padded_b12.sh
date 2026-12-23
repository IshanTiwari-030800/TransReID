#!/bin/bash
# Stage 1 for ViT-B/12 with the student's input zero-padded to full grid coverage (--pad_to_patch 1): at 256 px the 12-px
# grid drops the last 4 rows (and, at width 128, the last 8 columns); padding at the bottom / right to the next multiple
# of 12 (Market 256x128 -> 264x132, grid 22x11; VeRi-776 256x256 -> 264x264, grid 22x22) lets it see every pixel, the
# padded pixels masked by being zero after normalisation. Teacher unchanged (unpadded image). Otherwise exactly the
# unpadded siblings: market_vit_b16_to_b12_e100 (submit_market_b16_to_b12_b8.sh: 1 GPU, batch 384, 100 epochs; test cos
# 0.848) and veri_vit_b16_to_b12_e100 (submit_veri_b16_to_b12.sh: 3 GPUs, batch 960, 100 epochs; test cos 0.939).
# No FOLLOW: stage 2 would need the same padding in the TransReID data pipeline; this run only checks the alignment.
set -euo pipefail
cd /mnt/data/ishant/TransReID
if [[ "${1:-}" == market_e150 ]]; then
  # 2026-10-26: Market B/12 padded, longer and warmer: market_vit_b16_to_b12_e100_pad (test cos 0.917) with --epochs 150
  # --lr 3e-4 (the lr of the earlier sweep's lr3e-4 run); everything else unchanged.
  OUT=/mnt/data/ishant/TransReID/runs/encoder_distill/market_vit_b16_to_b12_e150_lr3e-4_pad
  mkdir -p $OUT
  CHAIN=1 MIN_FREE_GB=40 sbatch --job-name=ed-mkt-b12-pad2 --gres=gpu:1 --cpus-per-task=12 --mem=96G --output=$OUT/slurm_%j.log \
    slurm/distill_encoder.sh configs/Market/vit_base_p12.yml --out $OUT --epochs 150 --lr 3e-4 --batch 384 --student_patch 12 --workers 8 \
    --pad_to_patch 1 DATASETS.ROOT_DIR /mnt/data/ishant/datasets/
  exit 0
fi
OUT=/mnt/data/ishant/TransReID/runs/encoder_distill/market_vit_b16_to_b12_e100_pad
mkdir -p $OUT
CHAIN=1 MIN_FREE_GB=40 sbatch --job-name=ed-mkt-b12-pad --gres=gpu:1 --cpus-per-task=12 --mem=96G --output=$OUT/slurm_%j.log \
  slurm/distill_encoder.sh configs/Market/vit_base_p12.yml --out $OUT --epochs 100 --batch 384 --student_patch 12 --workers 8 \
  --pad_to_patch 1 DATASETS.ROOT_DIR /mnt/data/ishant/datasets/
OUT=/mnt/data/ishant/TransReID/runs/encoder_distill/veri_vit_b16_to_b12_e100_pad
mkdir -p $OUT
CHAIN=1 MIN_FREE_GB=40 sbatch --job-name=ed-veri-b12-pad --gres=gpu:3 --cpus-per-task=24 --mem=128G --output=$OUT/slurm_%j.log \
  slurm/distill_encoder.sh configs/VeRi/vit_base_p12.yml --out $OUT --epochs 100 --batch 960 --student_patch 12 \
  --pad_to_patch 1 DATASETS.ROOT_DIR /mnt/data/ishant/datasets/VeRI-776/
