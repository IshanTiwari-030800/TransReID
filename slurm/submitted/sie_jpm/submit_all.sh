#!/bin/bash
# Queues the native TransReID SIE + JPM runs one after another: VeRi-776 p12 -> VeRi-776 p8 -> Market p8 (resumes).
# Market p12 finished first (job 3185); Market p8 was paused at Ishant's request to run VeRi-776 first.
# Base recipe of the sibling runs in /mnt/data/ishant/TransReID/runs/baseline/{market_vit_base_p12_seed42, market_vit_base_p8_seed42,
# veri_vit_base_p12, veri_vit_base_p8} (100 epochs, SGD lr 0.016, batch 128, 1 GPU, same seeds) + the TransReID
# authors' SIE / JPM settings (configs/{Market,VeRi}/vit_transreid.yml). Stride = patch size (no overlapping patches).
# Control line (eval/control_mAP, drawn in the eval/mAP chart) = TransReID paper Table 6, ViT-B/16 TransReID, stride 16
# (SIE + JPM, no overlapping patches): Market-1501 88.2 mAP (camera SIE), VeRi-776 80.6 (camera + viewpoint SIE).
# (Market p12 and the first epochs of Market p8 logged the earlier TransReID* line, 88.9.)
export RUN_GROUP=sie_jpm   # slurm/train.sh writes to runs/$RUN_GROUP/<run>
set -euo pipefail
cd /mnt/data/ishant/TransReID
COMMON=(SOLVER.MAX_EPOCHS 100 MODEL.JPM True MODEL.RE_ARRANGE True MODEL.SIE_CAMERA True MODEL.SIE_COE 3.0
        WANDB.PROJECT transreid-jpm-sie)
MARKET=("${COMMON[@]}" DATASETS.ROOT_DIR /mnt/data/ishant/datasets/ SOLVER.SEED 42 WANDB.CONTROL_MAP 0.882)
VERI=("${COMMON[@]}" MODEL.SIE_VIEW True MODEL.SHIFT_NUM 8 DATASETS.ROOT_DIR /mnt/data/ishant/datasets/VeRI-776/
      WANDB.CONTROL_MAP 0.806)
PW=/mnt/data/ishant/pretrained_weights
DEP=()
sub() {  # sub <job name> <run> <config> [KEY VALUE ...]
  local name=$1 run=$2; shift 2
  mkdir -p runs/sie_jpm/$run
  local id; id=$(CHAIN=1 sbatch --parsable "${DEP[@]}" --job-name="$name" --output="runs/sie_jpm/$run/slurm_%j.log" slurm/train.sh "$run" "$@")
  echo "$run: job $id"; DEP=(--dependency=afterany:$id)
}
sub sj-veri-p12   veri_vit_base_p12_sie_jpm   configs/VeRi/vit_base_p12.yml   "${VERI[@]}"   MODEL.PRETRAIN_PATH $PW/imagenet_vit12.pth SOLVER.CHECKPOINT_PERIOD 100
sub sj-veri-p8    veri_vit_base_p8_sie_jpm    configs/VeRi/vit_base_p8.yml    "${VERI[@]}"   MODEL.PRETRAIN_PATH $PW/imagenet_vit8.pth MODEL.GRAD_CHECKPOINT True
sub sj-market-p8  market_vit_base_p8_sie_jpm  configs/Market/vit_base_p8.yml  "${MARKET[@]}" MODEL.PRETRAIN_PATH $PW/imagenet_vit8.pth MODEL.GRAD_CHECKPOINT True
