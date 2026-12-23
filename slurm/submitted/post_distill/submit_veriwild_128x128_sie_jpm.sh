#!/bin/bash
# VeRi-Wild TransReID SIE + JPM at 128x128 (Ishant 2026-11-07), one GPU each:
#   veriwild_vit_base_p16_control_sie_jpm_128x128     : ImageNet B/16, stride 16 (8x8 = 64 tokens)
#   veriwild_vit_base_p8_post_distill_sie_jpm_128x128 : re-aligned B/8 (veriwild_vit_b16_to_b8_e14), 16x16 = 256 tokens
# Recipe = the 128x128 baselines veriwild_vit_base_p16_control_128x128 / veriwild_vit_base_p8_post_distill_128x128
# (1 GPU, batch 256, lr 0.032, 100 epochs, grad checkpointing off, same seeds: B/16 default 1234, B/8 1235) plus the SIE + JPM
# settings of submit_veriwild_sie_jpm.sh (camera SIE, SIE_COE 3.0, JPM, RE_ARRANGE, SHIFT_NUM 8).
#   bash submit_veriwild_128x128_sie_jpm.sh b8|b16
export RUN_GROUP=post_distill   # slurm/train.sh writes to runs/$RUN_GROUP/<run>
set -euo pipefail
cd /mnt/data/ishant/TransReID
W=/mnt/data/ishant/pretrained_weights/jx_vit_base_p16_224-80ecf9dd.pth
B8=/mnt/data/ishant/TransReID/runs/encoder_distill/veriwild_vit_b16_to_b8_e14/vit_b8_realigned.pth
COMMON=(MODEL.DEVICE_ID "('0')" SOLVER.MAX_EPOCHS 100 SOLVER.IMS_PER_BATCH 256 SOLVER.BASE_LR 0.032
        INPUT.SIZE_TRAIN "[128, 128]" INPUT.SIZE_TEST "[128, 128]" MODEL.GRAD_CHECKPOINT False
        MODEL.JPM True MODEL.RE_ARRANGE True MODEL.SHIFT_NUM 8 MODEL.SIE_CAMERA True MODEL.SIE_COE 3.0
        DATASETS.ROOT_DIR /mnt/data/ishant/datasets/Veri-Wild/ WANDB.PROJECT VeriWild-lowres WANDB.CONTROL_MAP 0.825
        MODEL.DIST_TRAIN True SOLVER.RESUME True)
sub() {  # sub <run> <job name> <config> [KEY VALUE ...]
  local run=$1 name=$2 config=$3; shift 3
  mkdir -p runs/post_distill/$run
  sbatch --job-name=$name --gres=gpu:1 --cpus-per-task=16 --mem=96G --output=runs/post_distill/$run/slurm_%j.log \
    slurm/train.sh $run $config "${COMMON[@]}" "$@" OUTPUT_DIR /mnt/data/ishant/TransReID/runs/post_distill/$run
}
case ${1:-} in
  b16) sub veriwild_vit_base_p16_control_sie_jpm_128x128 vw-128-b16-sj configs/VeriWild/vit_base_p16_control.yml \
         MODEL.PRETRAIN_PATH $W ;;
  b8)  sub veriwild_vit_base_p8_post_distill_sie_jpm_128x128 vw-128-b8-sj configs/VeriWild/vit_base_p8.yml \
         MODEL.PRETRAIN_PATH $B8 SOLVER.SEED 1235 ;;
  # stride control (Ishant 2026-11-08): B/16 stride 8 + 4 px zero border as veriwild_vit_base_p16_s8_pad4_128x128 (16x16 = 256 tokens)
  b16s8) sub veriwild_vit_base_p16_s8_pad4_sie_jpm_128x128 vw-128-b16s8-sj configs/VeriWild/vit_base_p16_control.yml \
         MODEL.PRETRAIN_PATH $W MODEL.STRIDE_SIZE "[8, 8]" MODEL.PAD_BORDER 4 ;;
  *) echo "usage: $0 b8|b16|b16s8"; exit 2 ;;
esac
