#!/bin/bash
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=debug
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
# One TransReID training on the job's GPUs (torchrun DDP, also for 1 GPU). SIE / JPM are config switches:
#   baseline: nothing extra;  full TransReID: MODEL.JPM True MODEL.SIE_CAMERA True [MODEL.SIE_VIEW True]
#   post-distillation: MODEL.PRETRAIN_PATH runs/encoder_distill/<run>/vit_b<P>_distilled.pth
#   sbatch --job-name=<n> [--gres=gpu:<N> --cpus-per-task=<8N> --mem=<..>] --output=runs/<group>/<run>/slurm_%j.log \
#          slurm/train.sh <group>/<run> <config> [KEY VALUE ...]
# <group>: baseline, sie_jpm or post_distill (a bare <run> goes to $RUN_GROUP, default post_distill).
# With N GPUs pass the global batch (SOLVER.IMS_PER_BATCH) and MODEL.DEVICE_ID "('0,..,N-1')".
# Output: runs/<group>/<run>/; always resumes from checkpoint_latest.pth. CHAIN=1 at submit time: each job first queues its
# own continuation (afterany), until SOLVER.MAX_EPOCHS is reached.
set -euo pipefail
RUN="$1"; CONFIG="$2"; shift 2
ARGS=("$@")
BASE=/mnt/data/ishant/TransReID
[[ "$RUN" == */* ]] || RUN="${RUN_GROUP:-post_distill}/$RUN"
OUT="$BASE/runs/$RUN"; LOG="$OUT/train_log.txt"
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
module purge
module load python/3.11
module load rocm/6.2.4
source "/apps/software/anaconda3/etc/profile.d/conda.sh"
conda activate TransReID
cd "$BASE"

# gres.conf doesn't restrict visible cards: expose the physical GPUs whose indices equal the Slurm slots.
GPU_UUIDS=(GPU-eb46644a8c5d4e1f GPU-d15214a684825ef4 GPU-671a6b2f23cd8ce6 GPU-6796b15664f9f25f
           GPU-17b7be1aa9004ca8 GPU-a5ff767c22fb3096 GPU-428ca7e1eef4565b GPU-9a4d4be11adce22a)
JOB_GPUS="${SLURM_JOB_GPUS:-0,1}"
IFS=',' read -ra SLOTS <<< "$JOB_GPUS"
VIS=""; for s in "${SLOTS[@]}"; do VIS+="${GPU_UUIDS[$s]},"; done
export ROCR_VISIBLE_DEVICES="${VIS%,}"
export HIP_VISIBLE_DEVICES=$(seq -s, 0 $((${#SLOTS[@]}-1))) CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((${#SLOTS[@]}-1)))
export OMP_NUM_THREADS=8
echo "Job ${SLURM_JOB_ID:-none} on $(hostname), $(date), run $RUN, slots ${JOB_GPUS}, ${#SLOTS[@]} GPUs"

submit_copy() {
  sbatch --parsable "$@" --job-name="$SLURM_JOB_NAME" --gres=gpu:${#SLOTS[@]} --cpus-per-task="$SLURM_CPUS_PER_TASK" \
    --mem="${SLURM_MEM_PER_NODE}M" --output="$OUT/slurm_%j.log" "$BASE/slurm/train.sh" "$RUN" "$CONFIG" "${ARGS[@]}"
}
# Point every queued job of ours that waits on this job (afterany) at job $1 instead.
hand_over_dependents() {
  squeue -u "$USER" -h -t PD -o "%i %E" | awk -v me="$SLURM_JOB_ID" -v to="$1" '$1 != to && $2 ~ ("afterany:" me "[(]") {print $1}' |
    while read -r j; do scontrol update jobid="$j" dependency="afterany:$1" && echo "dependent job $j now waits on $1"; done
}

# Finished = the eval at the last epoch is in the log (MAX_EPOCHS from the args, eval every 10 epochs).
MAX_EPOCHS=$(awk '{for(i=1;i<NF;i++) if($i=="SOLVER.MAX_EPOCHS") print $(i+1)}' <<< "${ARGS[*]}")
if [[ -f "$LOG" ]] && grep -q "Validation Results - Epoch: ${MAX_EPOCHS}$" "$LOG"; then
  echo "Run finished (epoch $MAX_EPOCHS eval in train_log.txt): exiting without training."; exit 0
fi
FAILS_F="$OUT/chain_fails"
if [[ "${CHAIN:-0}" == 1 && "$(cat "$FAILS_F" 2>/dev/null || echo 0)" -ge 3 ]]; then
  echo "Chain stopped: the last 3 jobs crashed without finishing an epoch (see $FAILS_F)."; exit 0
fi

# Slot 7 (PCI dd:00.0) breaks RCCL in multi-GPU jobs ("Failed to find reverse path"): retry in 15 min.
if (( ${#SLOTS[@]} > 1 )) && [[ ",${JOB_GPUS}," == *",7,"* ]]; then
  echo "Slots ${JOB_GPUS} include slot 7, which breaks RCCL in multi-GPU jobs: resubmitting to start in 15 min, not running."
  NEW=$(submit_copy --begin=now+15minutes); echo "Submitted batch job $NEW"; hand_over_dependents "$NEW"; exit 0
fi

# Processes outside Slurm can fill a card Slurm thinks is free: if any card has < MIN_FREE_GB, retry in 15 min.
MIN_FREE_GB=${MIN_FREE_GB:-40}
for s in "${SLOTS[@]}"; do
  uid="${GPU_UUIDS[$s]#GPU-}"; total=""; used=""
  for d in /sys/class/drm/card*/device; do
    if [[ "$(cat "$d/unique_id" 2>/dev/null)" == "$uid" ]]; then
      total=$(cat "$d/mem_info_vram_total" 2>/dev/null || true); used=$(cat "$d/mem_info_vram_used" 2>/dev/null || true); break
    fi
  done
  if [[ -z "$total" || -z "$used" ]]; then free_gb=-1; else free_gb=$(( (total - used) / 1024**3 )); fi
  echo "GPU slot $s: ${free_gb} GB free"
  if (( free_gb < MIN_FREE_GB )); then
    echo "< ${MIN_FREE_GB} GB free (-1 = unreadable): resubmitting to start in 15 min, not running."
    NEW=$(submit_copy --begin=now+15minutes); echo "Submitted batch job $NEW"; hand_over_dependents "$NEW"; exit 0
  fi
done

if [[ "${CHAIN:-0}" == 1 ]]; then
  NEXT=$(submit_copy --dependency=afterany:"$SLURM_JOB_ID"); echo "Chain: continuation job $NEXT queued (afterany:$SLURM_JOB_ID)"
  hand_over_dependents "$NEXT"
fi

# Hang guard (27 Oct, after the 26 Oct node hang): a multi-GPU run is killed when its train_log.txt has not changed for
# WATCHDOG_MIN minutes (default 30; the longest normal silence, an evaluation, is ~6 min): SIGTERM to its whole process
# group, SIGKILL 60 s later. A stuck collective, data loader or exit then never holds the GPUs for hours; the kill counts
# like a crash and the chain continuation resumes from the checkpoint.
run_guarded() {  # run_guarded <log> <command ...>
  local log=$1 start pid ref i; shift
  start=$(date +%s)
  set -m; "$@" & pid=$!; set +m
  while kill -0 "$pid" 2>/dev/null; do
    sleep 60
    ref=$(stat -c %Y "$log" 2>/dev/null || echo "$start"); (( ref < start )) && ref=$start
    if (( $(date +%s) - ref > ${WATCHDOG_MIN:-30} * 60 )); then
      echo "$(date '+%F %T') watchdog: $log unchanged for ${WATCHDOG_MIN:-30} min: killing the run"
      kill -TERM -- "-$pid" 2>/dev/null; sleep 60; kill -KILL -- "-$pid" 2>/dev/null
      for i in $(seq 12); do kill -0 "$pid" 2>/dev/null || break; sleep 10; done
      if kill -0 "$pid" 2>/dev/null; then echo "watchdog: the run survived SIGKILL (stuck in the GPU driver?)"; return 137; fi
      break
    fi
  done
  wait "$pid"
}
GUARD=(); (( ${#SLOTS[@]} > 1 )) && GUARD=(run_guarded "$LOG")
EPOCHS_BEFORE=$(grep -c "Epoch [0-9]* done" "$LOG" 2>/dev/null || true)
PORT=$((20000 + ${SLURM_JOB_ID:-0} % 20000))
set +e
"${GUARD[@]}" torchrun --nproc_per_node=${#SLOTS[@]} --master_port $PORT train.py --config_file "$CONFIG" "${ARGS[@]}" \
  MODEL.DIST_TRAIN True SOLVER.RESUME True OUTPUT_DIR "$OUT"
rc=$?
set -e
if (( rc != 0 )) && [[ "$(grep -c "Epoch [0-9]* done" "$LOG" 2>/dev/null || true)" == "${EPOCHS_BEFORE:-0}" ]]; then
  echo $(( $(cat "$FAILS_F" 2>/dev/null || echo 0) + 1 )) > "$FAILS_F"
else
  echo 0 > "$FAILS_F"
fi
echo "Done at $(date) (exit $rc)"
exit $rc
