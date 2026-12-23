#!/bin/bash
# MSMT17 256x128 B/16 stride-8 controls, baseline + SIE+JPM (TransReID paper recipe), both outside Slurm on GPU 2, side by
# side (Ishant 2026-11-10 ~14:50: slot 2 allocated to chinmayp's interactive job 5345 but idle).
# Stride 8 at 256x128 -> 31x15 = 465 tokens (B/8 realigned: 32x16 = 512), as the Market 256x128 stride controls.
#   baseline : copy of msmt17_vit_base_p16_control (58.3) + MODEL.STRIDE_SIZE [8, 8]
#   SIE+JPM  : copy of msmt17_vit_base_p16_control_transreid_paper (62.6) + MODEL.STRIDE_SIZE [8, 8]
# Distinct fake SLURM_JOB_IDs give the two torchrun processes different master ports.
#   setsid nohup bash run_msmt17_256x128_b16_s8_pair_gpu2.sh > /dev/null 2>&1 &
export RUN_GROUP=post_distill   # slurm/train.sh writes to runs/$RUN_GROUP/<run>
BASE=/mnt/data/ishant/TransReID; cd $BASE
export GLOO_SOCKET_IFNAME=lo MIN_FREE_GB=0 SLURM_JOB_GPUS=2
W=/mnt/data/ishant/pretrained_weights/jx_vit_base_p16_224-80ecf9dd.pth
R1=msmt17_vit_base_p16_s8_control; R2=msmt17_vit_base_p16_s8_control_transreid_paper
mkdir -p runs/post_distill/$R1 runs/post_distill/$R2
SLURM_JOB_ID=94301 bash slurm/train.sh $R1 configs/Market/vit_base_p16_control.yml \
  MODEL.DEVICE_ID "('0')" SOLVER.MAX_EPOCHS 100 SOLVER.IMS_PER_BATCH 128 SOLVER.BASE_LR 0.016 SOLVER.SEED 42 \
  DATASETS.NAMES msmt17 DATASETS.ROOT_DIR /mnt/data/ishant/datasets/ WANDB.PROJECT MSMT17 WANDB.CONTROL_MAP 0.610 \
  MODEL.STRIDE_SIZE "[8, 8]" MODEL.PRETRAIN_PATH $W >> runs/post_distill/$R1/outside_slurm.log 2>&1 &
SLURM_JOB_ID=94302 bash slurm/train.sh $R2 configs/MSMT17/vit_transreid.yml \
  MODEL.DEVICE_ID "('0')" DATASETS.ROOT_DIR /mnt/data/ishant/datasets/ SOLVER.EVAL_PERIOD 30 \
  WANDB.PROJECT MSMT17 WANDB.CONTROL_MAP 0.649 MODEL.STRIDE_SIZE "[8, 8]" MODEL.PRETRAIN_PATH $W \
  >> runs/post_distill/$R2/outside_slurm.log 2>&1 &
wait
