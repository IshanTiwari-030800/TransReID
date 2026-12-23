#!/bin/bash
# Post-distill SIE + JPM, VeRi-776 ViT-B/8, variant of submit_veri_p8_post_distill_sie_jpm.sh: 1 GPU, batch 128,
# lr 0.024 (1.5x the linear-scaled 0.016 @ 128 of that run, which used 0.048 @ 384) and 150 epochs (cosine over 150).
# Everything else as that run (distilled init, camera + viewpoint SIE, SIE_COE 3.0, JPM, RE_ARRANGE, SHIFT_NUM 8,
# eval every 10). Reference line (eval/control_mAP) = from-scratch p8 SIE + JPM, 81.1 mAP.
export RUN_GROUP=post_distill   # slurm/train.sh writes to runs/$RUN_GROUP/<run>
set -euo pipefail
cd /mnt/data/ishant/TransReID
RUN=veri_vit_base_p8_post_distill_sie_jpm_lr024_e150
W=/mnt/data/ishant/TransReID/runs/encoder_distill/veri_vit_b16_to_b8_e100/vit_b8_distilled.pth
[[ -f "$W" ]] || { echo "missing $W"; exit 1; }
mkdir -p runs/post_distill/$RUN
CHAIN=1 sbatch --job-name=pd-veri-p8-sj150 --gres=gpu:1 --cpus-per-task=8 --mem=64G --output=runs/post_distill/$RUN/slurm_%j.log \
  slurm/train.sh $RUN configs/VeRi/vit_base_p8.yml \
  SOLVER.MAX_EPOCHS 150 MODEL.DEVICE_ID "('0')" SOLVER.IMS_PER_BATCH 128 SOLVER.BASE_LR 0.024 \
  MODEL.JPM True MODEL.RE_ARRANGE True MODEL.SHIFT_NUM 8 MODEL.SIE_CAMERA True MODEL.SIE_VIEW True MODEL.SIE_COE 3.0 \
  MODEL.PRETRAIN_PATH "$W" DATASETS.ROOT_DIR /mnt/data/ishant/datasets/VeRI-776/ \
  WANDB.PROJECT transreid-post-distill WANDB.CONTROL_MAP 0.811
