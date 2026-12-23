#!/bin/bash
# MSMT17 512x256, B/8 realigned and B/16, outside Slurm on GPU 3 (Ishant 2026-11-04 ~20:55: slot 3 still allocated to
# shishirk's 4475 but idle). TransReID baseline recipe as msmt17_vit_base_p8_post_distill / msmt17_vit_base_p16_control;
# only INPUT.SIZE_TRAIN/SIZE_TEST differ. Both run at the same time on the card; resume from checkpoint_latest.pth.
export RUN_GROUP=post_distill   # slurm/train.sh writes to runs/$RUN_GROUP/<run>
BASE=/mnt/data/ishant/TransReID; cd $BASE
export GLOO_SOCKET_IFNAME=lo MIN_FREE_GB=0 SLURM_JOB_GPUS=3
COMMON=(MODEL.DEVICE_ID "('0')" SOLVER.MAX_EPOCHS 100 SOLVER.IMS_PER_BATCH 128 SOLVER.BASE_LR 0.016 SOLVER.SEED 42
        DATASETS.NAMES msmt17 DATASETS.ROOT_DIR /mnt/data/ishant/datasets/ WANDB.PROJECT MSMT17 WANDB.CONTROL_MAP 0.610
        INPUT.SIZE_TRAIN "[512, 256]" INPUT.SIZE_TEST "[512, 256]")
R8=msmt17_vit_base_p8_post_distill_512x256; R16=msmt17_vit_base_p16_control_512x256
mkdir -p runs/post_distill/$R8 runs/post_distill/$R16
SLURM_JOB_ID=94108 bash slurm/train.sh $R8 configs/Market/vit_base_p8.yml "${COMMON[@]}" MODEL.GRAD_CHECKPOINT True \
  MODEL.PRETRAIN_PATH /mnt/data/ishant/TransReID/runs/encoder_distill/msmt17_vit_b16_to_b8_e100/vit_b8_realigned.pth \
  >> runs/post_distill/$R8/outside_slurm.log 2>&1 &
SLURM_JOB_ID=94116 bash slurm/train.sh $R16 configs/Market/vit_base_p16_control.yml "${COMMON[@]}" \
  MODEL.PRETRAIN_PATH /mnt/data/ishant/pretrained_weights/jx_vit_base_p16_224-80ecf9dd.pth \
  >> runs/post_distill/$R16/outside_slurm.log 2>&1 &
wait
