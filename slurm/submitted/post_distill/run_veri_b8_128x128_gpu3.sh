#!/bin/bash
# VeRi-776 B/8 realigned at 128x128, outside Slurm on GPU 3 (Ishant 2026-11-05 ~10:00: slot 3 allocated to chinmayp's
# 4519_3 but idle). Same as the B/8 half of job 4486 (crashed at load: 'distilled' in the weight path) / job 4529
# (cancelled): recipe of veri_vit_base_p8_post_distill (100 epochs, batch 384, lr 0.048), 128x128, wandb Veri776-lowres;
# weights via the vit_b8_realigned.pth symlink (same file as vit_b8_distilled.pth).
# 09:52 restarted (resumes from epoch 3) with MODEL.GRAD_CHECKPOINT False for speed (Ishant); same maths.
export RUN_GROUP=post_distill   # slurm/train.sh writes to runs/$RUN_GROUP/<run>
BASE=/mnt/data/ishant/TransReID; cd $BASE
export GLOO_SOCKET_IFNAME=lo MIN_FREE_GB=0 SLURM_JOB_GPUS=3
R=veri_vit_base_p8_post_distill_128x128
SLURM_JOB_ID=94308 bash slurm/train.sh $R configs/VeRi/vit_base_p8.yml SOLVER.MAX_EPOCHS 100 MODEL.DEVICE_ID "('0')" \
  SOLVER.IMS_PER_BATCH 384 SOLVER.BASE_LR 0.048 DATASETS.ROOT_DIR /mnt/data/ishant/datasets/VeRI-776/ \
  WANDB.PROJECT Veri776-lowres INPUT.SIZE_TRAIN "[128, 128]" INPUT.SIZE_TEST "[128, 128]" WANDB.CONTROL_MAP 0.800 MODEL.GRAD_CHECKPOINT False \
  MODEL.PRETRAIN_PATH /mnt/data/ishant/TransReID/runs/encoder_distill/veri_vit_b16_to_b8_e100/vit_b8_realigned.pth \
  >> runs/post_distill/$R/outside_slurm.log 2>&1
