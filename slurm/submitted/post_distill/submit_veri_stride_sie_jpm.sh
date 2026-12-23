#!/bin/bash
# SIE + JPM stride controls on VeRi-776: ImageNet ViT-B/16 (16x16 patches) with overlapping stride 12 (21x21 = 441 tokens,
# = B/12) and stride 8 (31x31 = 961, ~ B/8's 1024), with exactly the arguments of our best re-aligned B/8 + SIE + JPM run
# (veri_vit_base_p8_post_distill_sie_jpm_lr024_e150, 83.2 mAP): 1 GPU, batch 128, lr 0.024, 150 epochs, default seed,
# camera + viewpoint SIE (SIE_COE 3.0), JPM (RE_ARRANGE, SHIFT_NUM 8), gradient checkpointing (as in vit_base_p8.yml; no
# effect on the maths). Only the backbone (config vit_base_p16_control.yml, jx ImageNet B/16 weights) and stride differ.
# The re-aligned B/12 counterpart runs with the same arguments once its stage 1 is done (submit_veri_p12_post_distill.sh).
# Reference line = 83.2.
export RUN_GROUP=post_distill   # slurm/train.sh writes to runs/$RUN_GROUP/<run>
set -euo pipefail
cd /mnt/data/ishant/TransReID
W=/mnt/data/ishant/pretrained_weights/jx_vit_base_p16_224-80ecf9dd.pth
for S in 12 8; do
  RUN=veri_vit_base_p16_s${S}_sie_jpm_lr024_e150
  mkdir -p runs/post_distill/$RUN
  CHAIN=1 sbatch --job-name=pd-veri-b16s${S}-sj --gres=gpu:1 --cpus-per-task=8 --mem=64G --output=runs/post_distill/$RUN/slurm_%j.log \
    slurm/train.sh $RUN configs/VeRi/vit_base_p16_control.yml \
    SOLVER.MAX_EPOCHS 150 MODEL.DEVICE_ID "('0')" SOLVER.IMS_PER_BATCH 128 SOLVER.BASE_LR 0.024 \
    MODEL.JPM True MODEL.RE_ARRANGE True MODEL.SHIFT_NUM 8 MODEL.SIE_CAMERA True MODEL.SIE_VIEW True MODEL.SIE_COE 3.0 \
    MODEL.PRETRAIN_PATH "$W" DATASETS.ROOT_DIR /mnt/data/ishant/datasets/VeRI-776/ \
    WANDB.PROJECT transreid-post-distill WANDB.CONTROL_MAP 0.832 \
    MODEL.STRIDE_SIZE "[$S, $S]" MODEL.GRAD_CHECKPOINT True
done
