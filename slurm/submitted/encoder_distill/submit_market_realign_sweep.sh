#!/bin/bash
# Market-1501 stage 1 is under-aligned (Market-test cosine p8 0.919, p12 0.848, flat from epoch ~10-40; VeRi-776 p8: 0.973).
# Sweep to bring it close to the VeRi level, for p8 and p12, each changing one thing from submit_market_b16_to_b12_b8.sh
# (AdamW lr 1e-4, wd 0.05, 5 warmup epochs + cosine, global batch 384, 100 epochs, (1 - cos) + MSE on the final CLS):
#   e300        : 300 epochs
#   lr3e-4      : lr 3e-4
#   mkt+veri    : + the VeRi-776 training images (37.7k; 50.6k in total), at Market's 256x128
# All on 1 GPU (same global batch; the Market p8 run used 2 GPUs, which does not change the maths). No stage 2 follows:
# the best variant (Market-test cosine) is picked first.
set -euo pipefail
cd /mnt/data/ishant/TransReID
sub() {  # sub <P> <tag> [args ...]
  local P=$1 tag=$2; shift 2
  local OUT=/mnt/data/ishant/TransReID/runs/encoder_distill/market_vit_b16_to_b${P}_$tag
  mkdir -p $OUT
  CHAIN=1 MIN_FREE_GB=40 sbatch --job-name=ed-mkt-b$P-$tag --gres=gpu:1 --cpus-per-task=12 --mem=96G --output=$OUT/slurm_%j.log \
    slurm/distill_encoder.sh configs/Market/vit_base_p$P.yml --out $OUT --batch 384 --student_patch $P --workers 8 "$@" \
    DATASETS.ROOT_DIR /mnt/data/ishant/datasets/
}
for P in 8 12; do
  sub $P e300     --epochs 300
  sub $P lr3e-4   --epochs 100 --lr 3e-4
  sub $P mkt+veri --epochs 100 --extra_train veri:/mnt/data/ishant/datasets/VeRI-776/
done
