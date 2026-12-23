#!/bin/bash
# Second seed (SOLVER.SEED 1234, TransReID default; first runs seed 42) of the two Market comparators of the stride
# controls, recipe of market_post_distill.sh / submit_market_p8_swap_controls.sh (2 GPUs, batch 256, lr 0.032, 100 epochs):
#   market_vit_base_p12_post_distill_seed1234       : re-aligned B/12 (stage 1 on Market), first seed 87.8
#   market_vit_base_p8_post_distill_verifit_seed1234 : re-aligned B/8 (stage 1 on VeRi-776), first seed 88.8
export RUN_GROUP=post_distill   # slurm/train.sh writes to runs/$RUN_GROUP/<run>
set -euo pipefail
cd /mnt/data/ishant/TransReID
E=/mnt/data/ishant/TransReID/runs/encoder_distill
COMMON=(SOLVER.MAX_EPOCHS 100 MODEL.DEVICE_ID "('0,1')" SOLVER.IMS_PER_BATCH 256 SOLVER.BASE_LR 0.032 SOLVER.SEED 1234
        DATASETS.ROOT_DIR /mnt/data/ishant/datasets/ WANDB.PROJECT transreid-post-distill)
sub() {  # sub <run> <job name> <P> <weights> <control>
  [[ -f "$4" ]] || { echo "missing $4"; exit 1; }
  mkdir -p runs/post_distill/$1
  CHAIN=1 sbatch --job-name=$2 --gres=gpu:2 --cpus-per-task=16 --mem=96G --output=runs/post_distill/$1/slurm_%j.log \
    slurm/train.sh $1 configs/Market/vit_base_p$3.yml "${COMMON[@]}" MODEL.PRETRAIN_PATH "$4" WANDB.CONTROL_MAP $5
}
sub market_vit_base_p12_post_distill_seed1234        pd-mkt-p12-s2  12 $E/market_vit_b16_to_b12_e100/vit_b12_distilled.pth 0.878
sub market_vit_base_p8_post_distill_verifit_seed1234 pd-mkt-p8vf-s2 8  $E/veri_vit_b16_to_b8_e100/vit_b8_realigned.pth 0.888
