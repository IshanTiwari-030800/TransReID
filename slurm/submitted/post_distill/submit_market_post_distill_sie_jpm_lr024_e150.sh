#!/bin/bash
# Market-1501 post-distill SIE + JPM, p12 and p8, warmer and longer, as the VeRi-776 run
# (submit_veri_p8_post_distill_sie_jpm_lr024_e150.sh): 1 GPU, batch 128, lr 0.024 (1.5x the linear-scaled 0.016 @ 128),
# 150 epochs (cosine over 150). Otherwise as market_post_distill.sh's SIE + JPM runs (distilled init, camera SIE,
# SIE_COE 3.0, JPM, RE_ARRANGE, seed 42, eval every 10). Reference line = from-scratch SIE + JPM: p12 88.9, p8 89.1.
export RUN_GROUP=post_distill   # slurm/train.sh writes to runs/$RUN_GROUP/<run>
set -euo pipefail
cd /mnt/data/ishant/TransReID
for P in 12 8; do
  case $P in 12) C=0.889 ;; 8) C=0.891 ;; esac
  W=/mnt/data/ishant/TransReID/runs/encoder_distill/market_vit_b16_to_b${P}_e100/vit_b${P}_distilled.pth
  [[ -f "$W" ]] || { echo "missing $W"; exit 1; }
  RUN=market_vit_base_p${P}_post_distill_sie_jpm_lr024_e150
  mkdir -p runs/post_distill/$RUN
  CHAIN=1 sbatch --job-name=pd-mkt-p$P-sj150 --gres=gpu:1 --cpus-per-task=8 --mem=64G --output=runs/post_distill/$RUN/slurm_%j.log \
    slurm/train.sh $RUN configs/Market/vit_base_p$P.yml \
    SOLVER.MAX_EPOCHS 150 MODEL.DEVICE_ID "('0')" SOLVER.IMS_PER_BATCH 128 SOLVER.BASE_LR 0.024 SOLVER.SEED 42 \
    MODEL.JPM True MODEL.RE_ARRANGE True MODEL.SIE_CAMERA True MODEL.SIE_COE 3.0 \
    MODEL.PRETRAIN_PATH "$W" DATASETS.ROOT_DIR /mnt/data/ishant/datasets/ \
    WANDB.PROJECT transreid-post-distill WANDB.CONTROL_MAP $C
done
