#!/bin/bash
# Matched-recipe controls for the VeRi-776 post-distill baseline (submit_veri_p8_post_distill.sh, 81.4 mAP): same
# recipe (configs/VeRi/vit_base_*.yml, 100 epochs, SGD, 3 GPUs, global batch 384, lr 0.048, default seed, eval every 10,
# fused attention), but without stage 1:
#   veri_vit_base_p16_matched     : ImageNet ViT-B/16 (jx weights)                 (1-GPU recipe gave 79.1)
#   veri_vit_base_p8_interp_matched: patch-interpolated ViT-B/8 (imagenet_vit8.pth) (1-GPU recipe gave 80.0)
# Reference line (eval/control_mAP) = the post-distill baseline, 81.4 mAP.
export RUN_GROUP=post_distill   # slurm/train.sh writes to runs/$RUN_GROUP/<run>
set -euo pipefail
cd /mnt/data/ishant/TransReID
PW=/mnt/data/ishant/pretrained_weights
COMMON=(SOLVER.MAX_EPOCHS 100 MODEL.DEVICE_ID "('0,1,2')" SOLVER.IMS_PER_BATCH 384 SOLVER.BASE_LR 0.048
        DATASETS.ROOT_DIR /mnt/data/ishant/datasets/VeRI-776/ WANDB.PROJECT transreid-post-distill WANDB.CONTROL_MAP 0.814)
sub() {  # sub <run> <job name> <config> [KEY VALUE ...]
  local run=$1 name=$2 config=$3; shift 3
  mkdir -p runs/post_distill/$run
  CHAIN=1 sbatch --job-name=$name --gres=gpu:3 --cpus-per-task=24 --mem=128G --output=runs/post_distill/$run/slurm_%j.log \
    slurm/train.sh $run $config "${COMMON[@]}" "$@"
}
sub veri_vit_base_p16_matched      pd-veri-b16-m configs/VeRi/vit_base_p16_control.yml MODEL.PRETRAIN_PATH $PW/jx_vit_base_p16_224-80ecf9dd.pth
sub veri_vit_base_p8_interp_matched pd-veri-p8i-m configs/VeRi/vit_base_p8.yml          MODEL.PRETRAIN_PATH $PW/imagenet_vit8.pth
