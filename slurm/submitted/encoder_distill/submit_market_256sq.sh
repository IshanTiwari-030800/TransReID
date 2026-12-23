#!/bin/bash
# Stage 1 on Market-1501 at 256x256 input (instead of 256x128): at 256x128 the B/16 teacher has only 16x8 = 128 tokens and
# its feature is too sensitive to the patch grid for a 12/8-px student to match (alignment ceiling ~0.92-0.93); at 256x256
# it has 256 tokens, as on VeRi-776 (0.973). Recipe of the Market e100 runs (submit_market_b16_to_b12_b8.sh: AdamW lr
# 1e-4, wd 0.05, 5 warmup epochs + cosine, batch 384, 100 epochs, (1 - cos) + MSE on the final CLS; p8 on 2 GPUs, p12 on
# 1) with only INPUT.SIZE_TRAIN / SIZE_TEST [256, 256]; p12 also zero-padded to 264x264 (22x22 grid), as the VeRi-776
# padded run. No FOLLOW: Ishant looks at the alignment before stage 2.
set -euo pipefail
cd /mnt/data/ishant/TransReID
sub() {  # sub <P> <GPUs> <tag> [args ...]
  local P=$1 N=$2 tag=$3; shift 3
  local OUT=/mnt/data/ishant/TransReID/runs/encoder_distill/market_vit_b16_to_b${P}_e100_$tag
  mkdir -p $OUT
  CHAIN=1 MIN_FREE_GB=40 sbatch --job-name=ed-mkt-b$P-256sq --gres=gpu:$N --cpus-per-task=$((8 * N + 4)) --mem=96G \
    --output=$OUT/slurm_%j.log \
    slurm/distill_encoder.sh configs/Market/vit_base_p$P.yml --out $OUT --epochs 100 --batch 384 --student_patch $P --workers 8 "$@" \
    DATASETS.ROOT_DIR /mnt/data/ishant/datasets/ INPUT.SIZE_TRAIN "[256, 256]" INPUT.SIZE_TEST "[256, 256]"
}
sub 8 2 256sq
sub 12 1 256sq_pad --pad_to_patch 1
