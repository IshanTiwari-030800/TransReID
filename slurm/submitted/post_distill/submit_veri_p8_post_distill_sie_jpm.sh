#!/bin/bash
# Stage 2 with SIE + JPM: TransReID ViT-B/8 on VeRi-776 initialised from the stage-1 encoder distillation
# (/mnt/data/ishant/TransReID/runs/encoder_distill/veri_vit_b16_to_b8_e100/vit_b8_distilled.pth). Recipe of the
# post-distill baseline (submit_veri_p8_post_distill.sh: configs/VeRi/vit_base_p8.yml, 100 epochs, SGD, 3 GPUs, global
# batch 384, lr 0.048, eval every 10) + the SIE / JPM settings of the from-scratch VeRi-776 p8 SIE + JPM run
# (/mnt/data/ishant/TransReID/slurm/submitted/sie_jpm/submit_all.sh: camera + viewpoint SIE, SIE_COE 3.0, JPM, RE_ARRANGE, SHIFT_NUM 8).
# Reference line in the eval/mAP chart (eval/control_mAP) = that from-scratch p8 SIE + JPM run, 81.1 mAP.
export RUN_GROUP=post_distill   # slurm/train.sh writes to runs/$RUN_GROUP/<run>
set -euo pipefail
cd /mnt/data/ishant/TransReID
RUN=veri_vit_base_p8_post_distill_sie_jpm
W=/mnt/data/ishant/TransReID/runs/encoder_distill/veri_vit_b16_to_b8_e100/vit_b8_distilled.pth
[[ -f "$W" ]] || { echo "missing $W"; exit 1; }
mkdir -p runs/post_distill/$RUN
CHAIN=1 sbatch --job-name=pd-veri-p8-sj --gres=gpu:3 --cpus-per-task=24 --mem=128G --output=runs/post_distill/$RUN/slurm_%j.log \
  slurm/train.sh $RUN configs/VeRi/vit_base_p8.yml \
  SOLVER.MAX_EPOCHS 100 MODEL.DEVICE_ID "('0,1,2')" SOLVER.IMS_PER_BATCH 384 SOLVER.BASE_LR 0.048 \
  MODEL.JPM True MODEL.RE_ARRANGE True MODEL.SHIFT_NUM 8 MODEL.SIE_CAMERA True MODEL.SIE_VIEW True MODEL.SIE_COE 3.0 \
  MODEL.PRETRAIN_PATH "$W" DATASETS.ROOT_DIR /mnt/data/ishant/datasets/VeRI-776/ \
  WANDB.PROJECT transreid-post-distill WANDB.CONTROL_MAP 0.811
