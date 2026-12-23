#!/bin/bash
# VeRi-776 p8 warm start: fine-tune the trained ViT-B/8 TransReID model without SIE / JPM
# (/mnt/data/ishant/TransReID/runs/baseline/veri_vit_base_p8/transformer_best.pth, 80.0 mAP) with SIE (camera + view) + JPM added
# (MODEL.INIT_TRANSREID: backbone, JPM branches = its last block + norm, neck / classifier copied into every head;
# SIE embeddings fresh). 40 epochs, 1 GPU, batch 128, lr 0.004 (1/4 of the from-scratch 0.016), 5 warmup epochs +
# cosine, eval every 10, gradient-norm logging (WANDB.LOG_GRADS). Otherwise as the from-scratch VeRi SIE + JPM runs
# (submit_all.sh). Two-stage training (100 + 40 epochs): report it as such.
export RUN_GROUP=sie_jpm   # slurm/train.sh writes to runs/$RUN_GROUP/<run>
set -euo pipefail
cd /mnt/data/ishant/TransReID
RUN=veri_vit_base_p8_sie_jpm_warmstart
mkdir -p runs/sie_jpm/$RUN
CHAIN=1 sbatch --job-name=sj-veri-p8-ws --output=runs/sie_jpm/$RUN/slurm_%j.log slurm/train.sh $RUN configs/VeRi/vit_base_p8.yml \
  SOLVER.MAX_EPOCHS 40 SOLVER.BASE_LR 0.004 MODEL.JPM True MODEL.RE_ARRANGE True MODEL.SIE_CAMERA True MODEL.SIE_COE 3.0 \
  MODEL.SIE_VIEW True MODEL.SHIFT_NUM 8 DATASETS.ROOT_DIR /mnt/data/ishant/datasets/VeRI-776/ \
  WANDB.PROJECT transreid-jpm-sie WANDB.CONTROL_MAP 0.806 WANDB.LOG_GRADS True \
  MODEL.PRETRAIN_PATH /mnt/data/ishant/pretrained_weights/imagenet_vit8.pth MODEL.GRAD_CHECKPOINT True \
  MODEL.INIT_TRANSREID /mnt/data/ishant/TransReID/runs/baseline/veri_vit_base_p8/transformer_best.pth
