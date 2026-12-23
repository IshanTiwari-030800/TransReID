#!/bin/bash
# MSMT17 128x64 B/16 stride-7 control, outside Slurm on GPU 2 (Ishant 2026-11-04 ~23:00: slot 2 allocated to shishirk's
# 4476 but idle). As msmt17_vit_base_p16_control_128x64; only MODEL.STRIDE_SIZE [7, 7] differs -> 17x7 = 119 tokens
# (B/8 realigned at 128x64: 16x8 = 128): denser sampling vs finer tokenization.
export RUN_GROUP=post_distill   # slurm/train.sh writes to runs/$RUN_GROUP/<run>
BASE=/mnt/data/ishant/TransReID; cd $BASE
export GLOO_SOCKET_IFNAME=lo MIN_FREE_GB=0 SLURM_JOB_GPUS=2
R=msmt17_vit_base_p16_s7_control_128x64; mkdir -p runs/post_distill/$R
SLURM_JOB_ID=94207 bash slurm/train.sh $R configs/Market/vit_base_p16_control.yml \
  MODEL.DEVICE_ID "('0')" SOLVER.MAX_EPOCHS 100 SOLVER.IMS_PER_BATCH 128 SOLVER.BASE_LR 0.016 SOLVER.SEED 42 \
  DATASETS.NAMES msmt17 DATASETS.ROOT_DIR /mnt/data/ishant/datasets/ WANDB.PROJECT MSMT17 WANDB.CONTROL_MAP 0.610 \
  INPUT.SIZE_TRAIN "[128, 64]" INPUT.SIZE_TEST "[128, 64]" MODEL.STRIDE_SIZE "[7, 7]" \
  MODEL.PRETRAIN_PATH /mnt/data/ishant/pretrained_weights/jx_vit_base_p16_224-80ecf9dd.pth \
  >> runs/post_distill/$R/outside_slurm.log 2>&1
