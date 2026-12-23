#!/bin/bash
# Market-1501 native controls at 256x256 input (instead of 256x128), each exactly its 256x128 sibling with only
# INPUT.SIZE_TRAIN / SIZE_TEST [256, 256] (B/12 unpadded, as the VeRi-776 native controls):
#   market_vit_base_p16_256sq         : runs/baseline/market_vit_base_p16_control (87.3): 1 GPU, batch 128, lr 0.016, 100 ep, seed 1234
#   market_vit_base_p12_256sq         : runs/baseline/market_vit_base_p12_seed42 (88.3): same, seed 42, imagenet_vit12
#   market_vit_base_p8_256sq          : runs/baseline/market_vit_base_p8_seed42 (87.9): same, seed 42, imagenet_vit8, grad checkpoint
#   market_vit_base_p12_256sq_sie_jpm : runs/sie_jpm/market_vit_base_p12_sie_jpm (88.9): + JPM, RE_ARRANGE, camera SIE 3.0
#   market_vit_base_p8_256sq_sie_jpm  : runs/sie_jpm/market_vit_base_p8_sie_jpm (89.1): same for B/8
#   market_vit_base_p16_s12_256sq     : runs/post_distill/market_vit_base_p16_s12 (88.2): B/16 stride 12, 2 GPUs, batch 256, lr 0.032, seed 42
#   market_vit_base_p16_s8_256sq      : runs/post_distill/market_vit_base_p16_s8 (88.6): B/16 stride 8, same
# Reference line (eval/control_mAP) = the 256x128 sibling.
export RUN_GROUP=post_distill   # slurm/train.sh writes to runs/$RUN_GROUP/<run>
set -euo pipefail
cd /mnt/data/ishant/TransReID
PW=/mnt/data/ishant/pretrained_weights
SQ=(INPUT.SIZE_TRAIN "[256, 256]" INPUT.SIZE_TEST "[256, 256]" DATASETS.ROOT_DIR /mnt/data/ishant/datasets/ SOLVER.MAX_EPOCHS 100
    WANDB.PROJECT transreid-post-distill)
ONE=(MODEL.DEVICE_ID "('0')" SOLVER.IMS_PER_BATCH 128 SOLVER.BASE_LR 0.016)
TWO=(MODEL.DEVICE_ID "('0,1')" SOLVER.IMS_PER_BATCH 256 SOLVER.BASE_LR 0.032 SOLVER.SEED 42)
SJ=(MODEL.JPM True MODEL.RE_ARRANGE True MODEL.SIE_CAMERA True MODEL.SIE_COE 3.0)
sub() {  # sub <run> <job name> <GPUs> <config> [KEY VALUE ...]
  local run=$1 name=$2 n=$3 config=$4; shift 4
  mkdir -p runs/post_distill/$run
  CHAIN=1 sbatch --job-name=$name --gres=gpu:$n --cpus-per-task=$((8 * n)) --mem=$((64 * n))G --output=runs/post_distill/$run/slurm_%j.log \
    slurm/train.sh $run $config "${SQ[@]}" "$@"
}
sub market_vit_base_p16_256sq         mkt-b16-256sq    1 configs/Market/vit_base_p16_control.yml "${ONE[@]}" \
  MODEL.PRETRAIN_PATH $PW/jx_vit_base_p16_224-80ecf9dd.pth WANDB.CONTROL_MAP 0.873
sub market_vit_base_p12_256sq         mkt-b12-256sq    1 configs/Market/vit_base_p12.yml "${ONE[@]}" SOLVER.SEED 42 \
  MODEL.PRETRAIN_PATH $PW/imagenet_vit12.pth WANDB.CONTROL_MAP 0.883
sub market_vit_base_p8_256sq          mkt-b8-256sq     1 configs/Market/vit_base_p8.yml "${ONE[@]}" SOLVER.SEED 42 \
  MODEL.PRETRAIN_PATH $PW/imagenet_vit8.pth MODEL.GRAD_CHECKPOINT True WANDB.CONTROL_MAP 0.879
sub market_vit_base_p12_256sq_sie_jpm mkt-b12-256sq-sj 1 configs/Market/vit_base_p12.yml "${ONE[@]}" SOLVER.SEED 42 "${SJ[@]}" \
  MODEL.PRETRAIN_PATH $PW/imagenet_vit12.pth WANDB.CONTROL_MAP 0.889
sub market_vit_base_p8_256sq_sie_jpm  mkt-b8-256sq-sj  1 configs/Market/vit_base_p8.yml "${ONE[@]}" SOLVER.SEED 42 "${SJ[@]}" \
  MODEL.PRETRAIN_PATH $PW/imagenet_vit8.pth MODEL.GRAD_CHECKPOINT True WANDB.CONTROL_MAP 0.891
sub market_vit_base_p16_s12_256sq     mkt-b16s12-256sq 2 configs/Market/vit_base_p16_control.yml "${TWO[@]}" \
  MODEL.STRIDE_SIZE "[12, 12]" MODEL.PRETRAIN_PATH $PW/jx_vit_base_p16_224-80ecf9dd.pth WANDB.CONTROL_MAP 0.882
sub market_vit_base_p16_s8_256sq      mkt-b16s8-256sq  2 configs/Market/vit_base_p16_control.yml "${TWO[@]}" \
  MODEL.STRIDE_SIZE "[8, 8]" MODEL.GRAD_CHECKPOINT True MODEL.PRETRAIN_PATH $PW/jx_vit_base_p16_224-80ecf9dd.pth WANDB.CONTROL_MAP 0.886
