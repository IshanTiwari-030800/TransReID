#!/bin/bash
# Why does the post-distill SIE + JPM VeRi-776 p8 run plateau near 83 mAP? Two variants of
# submit_veri_p8_post_distill_sie_jpm_lr024_e150.sh (1 GPU, batch 128, 150 epochs, distilled init, camera + viewpoint
# SIE, SIE_COE 3.0, JPM, RE_ARRANGE, SHIFT_NUM 8, eval every 10), each changing one thing, with gradient-norm logging:
#   lr048_e150    : lr 0.048 (2x)            - does a warmer lr help?
#   lr024_e150_ls : label smoothing (eps 0.1) - is the saturated ID loss (train acc 99.9%, loss ~0.03 from epoch ~40)
#                                               what stops the gains?
# Reference line (eval/control_mAP) = from-scratch p8 SIE + JPM, 81.1 mAP.
export RUN_GROUP=post_distill   # slurm/train.sh writes to runs/$RUN_GROUP/<run>
set -euo pipefail
cd /mnt/data/ishant/TransReID
W=/mnt/data/ishant/TransReID/runs/encoder_distill/veri_vit_b16_to_b8_e100/vit_b8_distilled.pth
[[ -f "$W" ]] || { echo "missing $W"; exit 1; }
COMMON=(SOLVER.MAX_EPOCHS 150 MODEL.DEVICE_ID "('0')" SOLVER.IMS_PER_BATCH 128
        MODEL.JPM True MODEL.RE_ARRANGE True MODEL.SHIFT_NUM 8 MODEL.SIE_CAMERA True MODEL.SIE_VIEW True MODEL.SIE_COE 3.0
        MODEL.PRETRAIN_PATH "$W" DATASETS.ROOT_DIR /mnt/data/ishant/datasets/VeRI-776/
        WANDB.PROJECT transreid-post-distill WANDB.CONTROL_MAP 0.811 WANDB.LOG_GRADS True)
sub() {  # sub <run> <job name> [KEY VALUE ...]; DEP=--dependency=... in the environment to wait on a job
  local run=$1 name=$2; shift 2
  mkdir -p runs/post_distill/$run
  CHAIN=1 sbatch ${DEP:-} --job-name=$name --gres=gpu:1 --cpus-per-task=8 --mem=64G --output=runs/post_distill/$run/slurm_%j.log \
    slurm/train.sh $run configs/VeRi/vit_base_p8.yml "${COMMON[@]}" "$@"
}
# Submitted 2026-10-21 22:22 (lr048, job 3320); the label-smoothing run was requeued to wait for the Market p12 stage-2
# SIE + JPM job (3324), so the Market runs get the 2-GPU slots first:
#   ./submit_veri_p8_post_distill_sie_jpm_ablate.sh ls 3324
case "${1:-all}" in
  all)   sub veri_vit_base_p8_post_distill_sie_jpm_lr048_e150    pd-veri-lr048 SOLVER.BASE_LR 0.048
         sub veri_vit_base_p8_post_distill_sie_jpm_lr024_e150_ls pd-veri-ls    SOLVER.BASE_LR 0.024 MODEL.IF_LABELSMOOTH on ;;
  ls)    DEP=--dependency=afterany:$2 sub veri_vit_base_p8_post_distill_sie_jpm_lr024_e150_ls pd-veri-ls \
           SOLVER.BASE_LR 0.024 MODEL.IF_LABELSMOOTH on ;;
esac
