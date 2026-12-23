#!/bin/bash
# SIE + JPM stride controls on VeRi-776 at 100 epochs: exactly submit_veri_stride_sie_jpm.sh (ImageNet ViT-B/16, stride
# 12 / 8, 1 GPU, batch 128, lr 0.024, camera + viewpoint SIE 3.0, JPM shift 8, gradient checkpointing) with
# SOLVER.MAX_EPOCHS 100 instead of 150. The re-aligned students keep 150 epochs on purpose: the extra 50 epochs make up
# for their imperfect alignment to the teacher, which the ImageNet B/16 controls don't need.
# 150-epoch results: stride 12 81.7, stride 8 82.9. Reference line = re-aligned B/8 + SIE + JPM, 83.2.
export RUN_GROUP=post_distill   # slurm/train.sh writes to runs/$RUN_GROUP/<run>
set -euo pipefail
cd /mnt/data/ishant/TransReID
W=/mnt/data/ishant/pretrained_weights/jx_vit_base_p16_224-80ecf9dd.pth
for S in 12 8; do
  RUN=veri_vit_base_p16_s${S}_sie_jpm_lr024_e100
  mkdir -p runs/post_distill/$RUN
  CHAIN=1 sbatch --job-name=pd-veri-b16s${S}-sj100 --gres=gpu:1 --cpus-per-task=8 --mem=64G --output=runs/post_distill/$RUN/slurm_%j.log \
    slurm/train.sh $RUN configs/VeRi/vit_base_p16_control.yml \
    SOLVER.MAX_EPOCHS 100 MODEL.DEVICE_ID "('0')" SOLVER.IMS_PER_BATCH 128 SOLVER.BASE_LR 0.024 \
    MODEL.JPM True MODEL.RE_ARRANGE True MODEL.SHIFT_NUM 8 MODEL.SIE_CAMERA True MODEL.SIE_VIEW True MODEL.SIE_COE 3.0 \
    MODEL.PRETRAIN_PATH "$W" DATASETS.ROOT_DIR /mnt/data/ishant/datasets/VeRI-776/ \
    WANDB.PROJECT transreid-post-distill WANDB.CONTROL_MAP 0.832 \
    MODEL.STRIDE_SIZE "[$S, $S]" MODEL.GRAD_CHECKPOINT True
done
