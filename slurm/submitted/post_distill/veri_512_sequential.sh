#!/bin/bash
# VeRi-776 high resolution (512x512) TransReID baselines, one after the other on 3 GPUs (Ishant 2026-11-07):
#   1. veri_vit_base_p16_matched_512x512        (ImageNet B/16,  recipe of veri_vit_base_p16_matched, 79.4 at 256)
#   2. veri_vit_base_p8_post_distill_512x512    (realigned B/8,  recipe of veri_vit_base_p8_post_distill, 81.4 at 256)
# Recipe = the 256x256 runs exactly (configs/VeRi/vit_base_*.yml, 100 epochs, SGD, global batch 384, lr 0.048, seed 1234,
# 3 GPUs); only INPUT.SIZE_TRAIN/SIZE_TEST [512, 512] and wandb project Veri776-highres change.
# Submits run 1 at once (3-GPU cap lifted for these), run 2 when run 1 has finished.
# Lean queue: nothing is parked in Slurm; this script waits outside it. Detached: setsid nohup bash veri_512_sequential.sh
export RUN_GROUP=post_distill   # slurm/train.sh writes to runs/$RUN_GROUP/<run>
BASE=/mnt/data/ishant/TransReID; cd $BASE
COMMON=(SOLVER.MAX_EPOCHS 100 MODEL.DEVICE_ID "('0,1,2')" SOLVER.IMS_PER_BATCH 384 SOLVER.BASE_LR 0.048
        DATASETS.ROOT_DIR /mnt/data/ishant/datasets/VeRI-776/ WANDB.PROJECT Veri776-highres
        INPUT.SIZE_TRAIN "[512, 512]" INPUT.SIZE_TEST "[512, 512]")
log() { echo "$(date '+%F %T') $*"; }
my_gpus() { squeue -u ishant -h -t R,CF -o "%b" | grep -oE "gpu:[0-9]+" | cut -d: -f2 | paste -sd+ | bc 2>/dev/null || echo 0; }
free_gb() { quota -w 2>/dev/null | awk '$1=="/dev/md0"{gsub(/\*/,"",$2); print int((209715200-$2)/1048576)}'; }

run() {  # run <name> <config> <job-name> [extra KEY VALUE ...]
  local R=$1 C=$2 J=$3; shift 3
  if grep -q "Validation Results - Epoch: 100$" runs/post_distill/$R/train_log.txt 2>/dev/null; then log "$R already finished"; return 0; fi
  # 3-GPU cap lifted by Ishant (2026-11-07 22:3x): submit right away, no wait for his other GPU jobs
  until (( $(free_gb) >= 3 )); do log "waiting: only $(free_gb) GB free in the quota (need 3: a VeRi-776 run peaks at ~2.3 GB of checkpoints)"; sleep 600; done
  mkdir -p runs/post_distill/$R
  local id; id=$(sbatch --parsable --job-name=$J --gres=gpu:3 --cpus-per-task=24 --mem=192G --output=runs/post_distill/$R/slurm_%j.log \
        slurm/train.sh $R $C "${COMMON[@]}" "$@")
  log "submitted $R as job $id"
  # slurm/train.sh resubmits itself in 15 min if it lands on slot 7: follow the newest job of this name until none is left
  while squeue -u ishant -h -n $J | grep -q .; do sleep 120; done
  if grep -q "Validation Results - Epoch: 100$" runs/post_distill/$R/train_log.txt; then log "$R finished"; return 0; fi
  log "$R stopped before epoch 100 (see runs/post_distill/$R): not starting the next run"; return 1
}

log "start; my GPUs in use: $(my_gpus); quota free: $(free_gb) GB"
run veri_vit_base_p16_matched_512x512 configs/VeRi/vit_base_p16_control.yml v512-b16 WANDB.CONTROL_MAP 0.814 \
    MODEL.PRETRAIN_PATH /mnt/data/ishant/pretrained_weights/jx_vit_base_p16_224-80ecf9dd.pth || exit 1
run veri_vit_base_p8_post_distill_512x512 configs/VeRi/vit_base_p8.yml v512-b8 WANDB.CONTROL_MAP 0.800 \
    MODEL.PRETRAIN_PATH /mnt/data/ishant/TransReID/runs/encoder_distill/veri_vit_b16_to_b8_e100/vit_b8_distilled.pth || exit 1
log "both 512x512 runs finished"
