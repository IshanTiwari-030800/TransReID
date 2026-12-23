#!/bin/bash
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=debug
# VeRi-776 at 128x128, B/8 realigned and B/16, as ONE 1-GPU Slurm job: both trainings run side by side on the job's card
# (Ishant 2026-11-05). Recipe = the 256x256 runs veri_vit_base_p8_post_distill (81.4) / veri_vit_base_p16_matched (79.4):
# configs/VeRi/vit_base_*.yml, 100 epochs, SGD, global batch 384, lr 0.048, default seed, eval every 10.
# Only differences: INPUT.SIZE_TRAIN/SIZE_TEST [128, 128], 1 GPU instead of 3 (same global batch), wandb project Veri776-lowres.
#   sbatch --job-name=veri-lowres-pair --gres=gpu:1 --cpus-per-task=24 --mem=128G \
#          --output=runs/post_distill/veri_lowres_pair_%j.log run_veri_lowres_pair.sh
# No clashes: each run has its own OUTPUT_DIR (train_log.txt, checkpoints, wandb run named after the dir) and its own
# stdout file runs/post_distill/<run>/slurm_<jobid>.log; slurm/train.sh derives the torchrun port from SLURM_JOB_ID, so the B/16 run
# gets SLURM_JOB_ID+10000 (port only; the real job id is in this file's log). Both resume from checkpoint_latest.pth.
export RUN_GROUP=post_distill   # slurm/train.sh writes to runs/$RUN_GROUP/<run>
BASE=/mnt/data/ishant/TransReID; cd $BASE
JID=${SLURM_JOB_ID:?run via sbatch}
echo "Job $JID on $(hostname), $(date), slot ${SLURM_JOB_GPUS}"

# Card check here (per-run MIN_FREE_GB would requeue the two runs as separate jobs): need >= 80 GB free, else retry in 15 min.
UU=(GPU-eb46644a8c5d4e1f GPU-d15214a684825ef4 GPU-671a6b2f23cd8ce6 GPU-6796b15664f9f25f
    GPU-17b7be1aa9004ca8 GPU-a5ff767c22fb3096 GPU-428ca7e1eef4565b GPU-9a4d4be11adce22a)
uid=${UU[$SLURM_JOB_GPUS]#GPU-}; free_gb=-1
for d in /sys/class/drm/card*/device; do
  if [[ "$(cat $d/unique_id 2>/dev/null)" == "$uid" ]]; then
    free_gb=$(( ($(cat $d/mem_info_vram_total) - $(cat $d/mem_info_vram_used)) / 1024**3 )); break; fi
done
echo "GPU slot $SLURM_JOB_GPUS: $free_gb GB free"
if (( free_gb < 80 )); then
  NEW=$(sbatch --parsable --begin=now+15minutes --job-name="$SLURM_JOB_NAME" --gres=gpu:1 --cpus-per-task="$SLURM_CPUS_PER_TASK" \
        --mem="${SLURM_MEM_PER_NODE}M" --output="$BASE/runs/post_distill/veri_lowres_pair_%j.log" "$BASE/slurm/submitted/post_distill/run_veri_lowres_pair.sh")
  echo "< 80 GB free: resubmitted as job $NEW (starts in 15 min), not running."; exit 0
fi

export GLOO_SOCKET_IFNAME=lo MIN_FREE_GB=0
COMMON=(SOLVER.MAX_EPOCHS 100 MODEL.DEVICE_ID "('0')" SOLVER.IMS_PER_BATCH 384 SOLVER.BASE_LR 0.048
        DATASETS.ROOT_DIR /mnt/data/ishant/datasets/VeRI-776/ WANDB.PROJECT Veri776-lowres
        INPUT.SIZE_TRAIN "[128, 128]" INPUT.SIZE_TEST "[128, 128]")
R8=veri_vit_base_p8_post_distill_128x128; R16=veri_vit_base_p16_matched_128x128
mkdir -p runs/post_distill/$R8 runs/post_distill/$R16
SLURM_JOB_ID=$JID bash slurm/train.sh $R8 configs/VeRi/vit_base_p8.yml "${COMMON[@]}" WANDB.CONTROL_MAP 0.800 \
  MODEL.PRETRAIN_PATH /mnt/data/ishant/TransReID/runs/encoder_distill/veri_vit_b16_to_b8_e100/vit_b8_distilled.pth \
  > runs/post_distill/$R8/slurm_$JID.log 2>&1 &
P8=$!
SLURM_JOB_ID=$((JID + 10000)) bash slurm/train.sh $R16 configs/VeRi/vit_base_p16_control.yml "${COMMON[@]}" WANDB.CONTROL_MAP 0.814 \
  MODEL.PRETRAIN_PATH /mnt/data/ishant/pretrained_weights/jx_vit_base_p16_224-80ecf9dd.pth \
  > runs/post_distill/$R16/slurm_$JID.log 2>&1 &
P16=$!
echo "started $R8 (pid $P8, log runs/post_distill/$R8/slurm_$JID.log) and $R16 (pid $P16, log runs/post_distill/$R16/slurm_$JID.log)"
wait $P8; rc8=$?; echo "$(date) $R8 exit $rc8"
wait $P16; rc16=$?; echo "$(date) $R16 exit $rc16"
exit $(( rc8 || rc16 ))
