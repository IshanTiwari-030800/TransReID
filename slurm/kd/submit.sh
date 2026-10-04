#!/bin/bash
# =============================================================================
# Submit one KD run as a chain of 24 h Slurm jobs; each job resumes from the previous one's checkpoint, and a job
# that starts after training already finished exits immediately.
#
#   slurm/kd/submit.sh <market|veri|veriwild> <soft_kd|hard_kd> <p12|p8> [CHAIN_LENGTH]
#   slurm/kd/submit.sh <market|veri|veriwild> baseline [CHAIN_LENGTH]
#
# Config:  configs/KD/<Market|VeRi|VeriWild>/<method>.yml
# Teacher: the ViT-Base/12 or /8 trained on the same dataset (configs/<dataset>/vit_base_<teacher>.yml and
#          /mnt/data/ishant/TransReID/logs/<run>/transformer_best.pth, see TEACHER_RUN below)
# Output:  kd_runs/<market1501|veri776|veriwild>/<method>_<teacher>/ (train_log.txt, metrics.jsonl, config.yaml,
#          slurm_<jobid>.log/.err, and the git-ignored *.pth checkpoints)
#
# W&B runs are named <dataset>_<method>_<teacher> (e.g. market1501_soft_kd_p8) and tagged with the dataset, KD
# method and teacher; the run config and notes hold the loss formula.
#
# Env: SPARE_GPUS  extra Slurm slots to book so the job can skip GPU 6 (default 1 for DDP runs, 0 otherwise)
#      AFTER       Slurm dependency for the first KD job, e.g. afterany:<last job of the teacher's training chain>
#                  or afterok:<smoke test job>; the run itself checks the teacher reached KD.TEACHER.EPOCHS
#      FINETUNE=1  after the KD chain succeeds, fine-tune its transformer_best.pth without KD
#                  (configs/KD/<dataset>/finetune.yml) into <run dir>_ft/, W&B run <dataset>_<method>_<teacher>_ft
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

DATASET="${1:?dataset: market, veri or veriwild}"
METHOD="${2:?method: baseline, soft_kd or hard_kd}"
shift 2

# Chain lengths cover the estimated run time (see kd/README.md) with about one job of slack.
case "$DATASET" in
    market)   CFG_DIR=Market;   OUT=market1501; NUM_GPUS=1; CHAIN=1; FT_CHAIN=1 ;;
    veri)     CFG_DIR=VeRi;     OUT=veri776;    NUM_GPUS=1; CHAIN=2; FT_CHAIN=1 ;;
    veriwild) CFG_DIR=VeriWild; OUT=veriwild;   NUM_GPUS=2; CHAIN=3; FT_CHAIN=1 ;;
    *) echo "unknown dataset $DATASET" >&2; exit 1 ;;
esac

TEACHER_ARGS=()
if [ "$METHOD" = baseline ]; then
    NAME="${OUT}_baseline"
    RUN_DIR="kd_runs/$OUT/baseline"
else
    TEACHER="${1:?teacher: p12 or p8}"; shift
    # Trained teacher runs under /mnt/data/ishant/TransReID/logs/ (all trained for 100 epochs)
    case "$DATASET-$TEACHER" in
        market-p12)   TEACHER_RUN=market_vit_base_p12 ;;
        market-p8)    TEACHER_RUN=market_vit_base_p8 ;;
        veri-p12)     TEACHER_RUN=veri_vit_base_p12 ;;
        veri-p8)      TEACHER_RUN=veri_vit_base_p8 ;;
        veriwild-p12) TEACHER_RUN=veriwild_vit_base_p12_ddp2 ;;
        veriwild-p8)  TEACHER_RUN=veriwild_vit_base_p8_ddp2 ;;
        *) echo "unknown teacher $TEACHER (p12 or p8)" >&2; exit 1 ;;
    esac
    TEACHER_CONFIG="configs/$CFG_DIR/vit_base_$TEACHER.yml"
    TEACHER_WEIGHT="/mnt/data/ishant/TransReID/logs/$TEACHER_RUN/transformer_best.pth"
    [ -f "$TEACHER_CONFIG" ] || { echo "no teacher config $TEACHER_CONFIG" >&2; exit 1; }
    TEACHER_ARGS=(KD.TEACHER.CONFIG "$TEACHER_CONFIG" KD.TEACHER.WEIGHT "$TEACHER_WEIGHT")
    NAME="${OUT}_${METHOD}_$TEACHER"
    RUN_DIR="kd_runs/$OUT/${METHOD}_$TEACHER"
fi
CHAIN="${1:-$CHAIN}"
CONFIG="configs/KD/$CFG_DIR/$METHOD.yml"
[ -f "$CONFIG" ] || { echo "no config $CONFIG" >&2; exit 1; }
mkdir -p "$RUN_DIR"   # Slurm doesn't create the directory for --output/--error

SPARE_GPUS="${SPARE_GPUS:-$([ "$NUM_GPUS" -gt 1 ] && echo 1 || echo 0)}"
FT_CONFIG="configs/KD/$CFG_DIR/finetune.yml"
if [ "${FINETUNE:-0}" = 1 ]; then
    [ -f "$FT_CONFIG" ] || { echo "FINETUNE=1 but no config $FT_CONFIG" >&2; exit 1; }
fi
sbatch_run() {   # <job name> <run dir> <dependency or ""> <train_kd.sh args...>
    local name=$1 dir=$2 dep=$3; shift 3
    sbatch --parsable ${dep:+--dependency=$dep} \
        --job-name="$name" \
        --gres="gpu:$((NUM_GPUS + SPARE_GPUS))" \
        --cpus-per-task=$((16 * NUM_GPUS)) --mem=$((64 * NUM_GPUS))GB \
        --output="$dir/slurm_%j.log" --error="$dir/slurm_%j.err" \
        --export=ALL,NUM_GPUS="$NUM_GPUS" \
        slurm/kd/train_kd.sh "$@"
}

dep="${AFTER:-}"
for i in $(seq 1 "$CHAIN"); do
    prev=$(sbatch_run "kd-$NAME" "$RUN_DIR" "$dep" \
        "$CONFIG" "${TEACHER_ARGS[@]}" OUTPUT_DIR "$RUN_DIR" WANDB.NAME "$NAME")
    echo "kd-$NAME: job $prev ($i/$CHAIN${dep:+, after $dep})"
    dep="afterany:$prev"
done

if [ "${FINETUNE:-0}" = 1 ]; then
    # The last KD job exits 0 once training is done (immediately, if an earlier job finished it).
    FT_DIR="${RUN_DIR}_ft"
    mkdir -p "$FT_DIR"
    TAGS="['distilled_${METHOD}'${TEACHER:+, 'teacher_vit_base_$TEACHER'}]"
    dep="afterok:$prev"
    for i in $(seq 1 "$FT_CHAIN"); do
        prev=$(sbatch_run "ft-$NAME" "$FT_DIR" "$dep" \
            "$FT_CONFIG" MODEL.PRETRAIN_PATH "$RUN_DIR/transformer_best.pth" OUTPUT_DIR "$FT_DIR" \
            WANDB.NAME "${NAME}_ft" WANDB.TAGS "$TAGS")
        echo "ft-$NAME: job $prev ($i/$FT_CHAIN, after ${dep#*:} $([ $i = 1 ] && echo succeeds || echo ends))"
        dep="afterany:$prev"
    done
fi
