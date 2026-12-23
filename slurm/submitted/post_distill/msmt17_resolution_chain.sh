#!/bin/bash
# MSMT17 resolution study (Ishant, 2026-11-04): B/8 realigned vs B/16 at 128x64 and 512x256, TransReID baseline recipe
# (as msmt17_vit_base_p8_post_distill / msmt17_vit_base_p16_control: 100 epochs, batch 128, lr 0.016, seed 42, 1 GPU),
# only INPUT.SIZE_TRAIN/SIZE_TEST differ; B/8 = the 256x128-realigned encoder, position embedding interpolated.
# 1. wait until shishirk's 4476 is no longer pending (and no other user's GPU job is pending), so our two jobs get both
#    GPUs that AdaSP frees;
# 2. submit B/8 and B/16 at 128x64 (1 GPU each), then cancel AdaSP (4474) right after its next epoch checkpoint;
# 3. 512x256 B/8 / B/16 follow their 128x64 run (afterany); AdaSP resumes on 2 GPUs after both 512x256 runs (afterany).
export RUN_GROUP=post_distill   # slurm/train.sh writes to runs/$RUN_GROUP/<run>
set -uo pipefail
BASE=/mnt/data/ishant/TransReID; cd $BASE
ADASP_JOB=4474; WAIT_JOB=4476
ADASP_DIR=$BASE/runs/post_distill/veriwild_vit_base_p16_s12_sie_jpm_adasp
log() { echo "$(date '+%b %d %H:%M:%S') $*"; }
COMMON=(MODEL.DEVICE_ID "('0')" SOLVER.MAX_EPOCHS 100 SOLVER.IMS_PER_BATCH 128 SOLVER.BASE_LR 0.016 SOLVER.SEED 42
        DATASETS.NAMES msmt17 DATASETS.ROOT_DIR /mnt/data/ishant/datasets/ WANDB.PROJECT MSMT17 WANDB.CONTROL_MAP 0.610)
B8W=/mnt/data/ishant/TransReID/runs/encoder_distill/msmt17_vit_b16_to_b8_e100/vit_b8_realigned.pth
B16W=/mnt/data/ishant/pretrained_weights/jx_vit_base_p16_224-80ecf9dd.pth
sub() {  # sub <jobname> <run> <config> <dep|-> <env> [args...]
  local name=$1 run=$2 cfg=$3 dep=$4 env=$5; shift 5; mkdir -p runs/post_distill/$run
  local d=(); [[ $dep != - ]] && d=(--dependency=afterany:$dep)
  sbatch --parsable "${d[@]}" --export=ALL,GLOO_SOCKET_IFNAME=lo${env:+,$env} --job-name=$name --gres=gpu:1 --cpus-per-task=8 --mem=64G \
    --output=runs/post_distill/$run/slurm_%j.log slurm/train.sh $run $cfg "${COMMON[@]}" "$@"
}

log "waiting for $WAIT_JOB to leave the pending queue"
while :; do
  st=$(squeue -h -j $WAIT_JOB -o %T 2>/dev/null)
  others=$(squeue -h -t PD -o "%u %b %r" | awk -v me="$USER" '$1 != me && $2 ~ /gpu/ && $3 ~ /^(Resources|Priority)$/' | wc -l)
  if [[ $st != PENDING && $others == 0 ]]; then log "$WAIT_JOB is ${st:-gone}; no other user's GPU job pending -> go"; break; fi
  sleep 60
done

J8a=$(sub msmt-b8-128x64 msmt17_vit_base_p8_post_distill_128x64 configs/Market/vit_base_p8.yml - "" \
      MODEL.GRAD_CHECKPOINT False MODEL.PRETRAIN_PATH $B8W INPUT.SIZE_TRAIN "[128, 64]" INPUT.SIZE_TEST "[128, 64]")
J16a=$(sub msmt-b16-128x64 msmt17_vit_base_p16_control_128x64 configs/Market/vit_base_p16_control.yml - "" \
      MODEL.PRETRAIN_PATH $B16W INPUT.SIZE_TRAIN "[128, 64]" INPUT.SIZE_TEST "[128, 64]")
log "submitted 128x64: B/8 $J8a, B/16 $J16a"
# 512x256 B/8 (2048 tokens) may exceed the 24 h limit: CHAIN=1 resumes it in a continuation job (AdaSP's dependency is handed over).
J8b=$(sub msmt-b8-512x256 msmt17_vit_base_p8_post_distill_512x256 configs/Market/vit_base_p8.yml $J8a CHAIN=1 \
      MODEL.GRAD_CHECKPOINT True MODEL.PRETRAIN_PATH $B8W INPUT.SIZE_TRAIN "[512, 256]" INPUT.SIZE_TEST "[512, 256]")
J16b=$(sub msmt-b16-512x256 msmt17_vit_base_p16_control_512x256 configs/Market/vit_base_p16_control.yml $J16a "" \
      MODEL.PRETRAIN_PATH $B16W INPUT.SIZE_TRAIN "[512, 256]" INPUT.SIZE_TEST "[512, 256]")
log "submitted 512x256 (afterany): B/8 $J8b after $J8a, B/16 $J16b after $J16a"

# Cancel AdaSP right after its next epoch checkpoint is written (skip if it already ended on its own).
running() { [[ $(squeue -h -j $ADASP_JOB -o %T 2>/dev/null) == RUNNING ]]; }
if ! running; then log "AdaSP $ADASP_JOB not running (finished?): no cancel, no resume job"; exit 0; fi
m0=$(stat -c %Y $ADASP_DIR/checkpoint_latest.pth)
until (( $(stat -c %Y $ADASP_DIR/checkpoint_latest.pth) > m0 )) || ! running; do sleep 10; done
if ! running; then log "AdaSP $ADASP_JOB ended on its own: no cancel, no resume job"; exit 0; fi
sleep 30; while ls $ADASP_DIR/*.tmp >/dev/null 2>&1; do sleep 5; done
scancel $ADASP_JOB; log "AdaSP $ADASP_JOB cancelled after checkpoint ($(grep -o 'Epoch [0-9]* done' $ADASP_DIR/train_log.txt | tail -1))"

JA=$(sbatch --parsable --dependency=afterany:$J8b:$J16b --export=ALL,GLOO_SOCKET_IFNAME=lo --job-name=vw-b16-adasp --gres=gpu:2 \
  --cpus-per-task=16 --mem=192G --output=runs/post_distill/veriwild_vit_base_p16_s12_sie_jpm_adasp/slurm_%j.log slurm/train.sh \
  veriwild_vit_base_p16_s12_sie_jpm_adasp configs/VeriWild/vit_base_p16_control.yml MODEL.DEVICE_ID "('0,1')" \
  SOLVER.IMS_PER_BATCH 256 SOLVER.BASE_LR 0.032 MODEL.JPM True MODEL.RE_ARRANGE True MODEL.SHIFT_NUM 8 MODEL.SIE_CAMERA True \
  MODEL.SIE_COE 3.0 MODEL.METRIC_LOSS_TYPE adasp MODEL.ADASP_TEMP 0.05 MODEL.ADASP_LOSS_WEIGHT 0.5 \
  DATASETS.ROOT_DIR /mnt/data/ishant/datasets/Veri-Wild/ WANDB.PROJECT transreid-post-distill WANDB.CONTROL_MAP 0.892 \
  SOLVER.MAX_EPOCHS 100 MODEL.PRETRAIN_PATH /mnt/data/ishant/pretrained_weights/jx_vit_base_p16_224-80ecf9dd.pth \
  MODEL.STRIDE_SIZE "[12, 12]")
log "AdaSP resume job $JA queued (afterany:$J8b:$J16b)"
