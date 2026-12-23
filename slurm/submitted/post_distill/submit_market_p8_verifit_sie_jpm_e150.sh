#!/bin/bash
# Market-1501 re-aligned ViT-B/8 + SIE + JPM from the encoder re-aligned on VeRi-776 images (best Market baseline: 88.8
# vs 88.4 for the Market-re-aligned one), recipe of market_vit_base_p8_post_distill_sie_jpm_lr024_e150 (89.5): 1 GPU,
# batch 128, lr 0.024, 150 epochs, seed 42, camera SIE, SIE_COE 3.0, JPM, RE_ARRANGE. Two input sizes:
#   256x128 (TransReID paper best at this size: TransReID* 88.9)   384x128 (TransReID paper best overall: TransReID* 89.5)
export RUN_GROUP=post_distill   # slurm/train.sh writes to runs/$RUN_GROUP/<run>
set -euo pipefail
cd /mnt/data/ishant/TransReID
W=/mnt/data/ishant/TransReID/runs/encoder_distill/veri_vit_b16_to_b8_e100/vit_b8_realigned.pth   # symlink, see submit_market_p8_swap_controls.sh
[[ -f "$W" ]] || { echo "missing $W"; exit 1; }
sub() {  # sub <run> <job name> <H> <control mAP>
  mkdir -p runs/post_distill/$1
  CHAIN=1 sbatch --job-name=$2 --gres=gpu:1 --cpus-per-task=8 --mem=64G --output=runs/post_distill/$1/slurm_%j.log \
    slurm/train.sh $1 configs/Market/vit_base_p8.yml \
    SOLVER.MAX_EPOCHS 150 MODEL.DEVICE_ID "('0')" SOLVER.IMS_PER_BATCH 128 SOLVER.BASE_LR 0.024 SOLVER.SEED 42 \
    MODEL.JPM True MODEL.RE_ARRANGE True MODEL.SIE_CAMERA True MODEL.SIE_COE 3.0 \
    INPUT.SIZE_TRAIN "[$3, 128]" INPUT.SIZE_TEST "[$3, 128]" \
    MODEL.PRETRAIN_PATH "$W" DATASETS.ROOT_DIR /mnt/data/ishant/datasets/ \
    WANDB.PROJECT transreid-post-distill WANDB.CONTROL_MAP $4
}
sub market_vit_base_p8_verifit_sie_jpm_lr024_e150      pd-mkt-vf-sj256 256 0.889
sub market_vit_base_p8_verifit_sie_jpm_lr024_e150_384  pd-mkt-vf-sj384 384 0.895
