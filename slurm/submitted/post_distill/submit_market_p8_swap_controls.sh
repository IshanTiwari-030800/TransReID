#!/bin/bash
# Market-1501 p8 TransReID baseline, recipe of the Market post-distill baseline (market_post_distill.sh: configs/Market/
# vit_base_p8.yml, 100 epochs, SGD, 2 GPUs, batch 256, lr 0.032, seed 42, eval every 10), with two other inits:
#   market_vit_base_p8_post_distill_verifit: p8 encoder distilled on the *VeRi-776* training images
#     (/mnt/data/ishant/TransReID/runs/encoder_distill/veri_vit_b16_to_b8_e100; its square 32x32 position grid is resized
#     to Market's 32x16 by TransReID's loader) - the swap of veri_vit_base_p8_post_distill_marketfit.
#     Loaded via the symlink vit_b8_realigned.pth: TransReID's load_param drops a token when resizing the position grid
#     of any file whose name contains 'distilled' (DeiT distillation token).
#   market_vit_base_p8_interp_matched: patch-interpolated imagenet_vit8.pth, no stage 1 (same-recipe reference).
# Reference line (eval/control_mAP) = Market-distilled p8 with this recipe (market_vit_base_p8_post_distill), 88.4 mAP.
export RUN_GROUP=post_distill   # slurm/train.sh writes to runs/$RUN_GROUP/<run>
set -euo pipefail
cd /mnt/data/ishant/TransReID
COMMON=(SOLVER.MAX_EPOCHS 100 MODEL.DEVICE_ID "('0,1')" SOLVER.IMS_PER_BATCH 256 SOLVER.BASE_LR 0.032 SOLVER.SEED 42
        DATASETS.ROOT_DIR /mnt/data/ishant/datasets/ WANDB.PROJECT transreid-post-distill WANDB.CONTROL_MAP 0.884)
sub() {  # sub <run> <job name> <weights>
  [[ -f "$3" ]] || { echo "missing $3"; exit 1; }
  mkdir -p runs/post_distill/$1
  CHAIN=1 sbatch --job-name=$2 --gres=gpu:2 --cpus-per-task=16 --mem=96G --output=runs/post_distill/$1/slurm_%j.log \
    slurm/train.sh $1 configs/Market/vit_base_p8.yml "${COMMON[@]}" MODEL.PRETRAIN_PATH "$3"
}
sub market_vit_base_p8_post_distill_verifit pd-mkt-p8-vfit \
  /mnt/data/ishant/TransReID/runs/encoder_distill/veri_vit_b16_to_b8_e100/vit_b8_realigned.pth
[[ "${1:-all}" == verifit ]] || sub market_vit_base_p8_interp_matched pd-mkt-p8i-m /mnt/data/ishant/pretrained_weights/imagenet_vit8.pth
