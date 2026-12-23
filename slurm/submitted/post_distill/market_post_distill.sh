#!/bin/bash
# Stage 2 on Market-1501 for one patch size P (12 or 8): TransReID baseline, then TransReID SIE + JPM, both initialised
# from the stage-1 encoder distillation (/mnt/data/ishant/TransReID/runs/encoder_distill/market_vit_b16_to_b<P>_e100/
# vit_b<P>_distilled.pth). Run by the stage-1 launcher (FOLLOW) when the distillation is done.
#   market_post_distill.sh <P>
# Recipe of the Market seed-42 siblings (/mnt/data/ishant/TransReID/runs/baseline/market_vit_base_p<P>_seed42; SIE + JPM as
# /mnt/data/ishant/TransReID/runs/sie_jpm/market_vit_base_p<P>_sie_jpm: camera SIE, SIE_COE 3.0, JPM, RE_ARRANGE):
# configs/Market/vit_base_p<P>.yml, 100 epochs, SGD, seed 42, eval every 10; on 2 GPUs (DDP) with global batch 256 and
# lr 0.032 (linear scaling from 0.016 @ 128, as the VeRi post-distill runs). Reference line (eval/control_mAP) = the
# from-scratch sibling: baseline p12 88.3 / p8 87.9, SIE + JPM p12 88.9 / p8 89.1.
# The SIE + JPM job waits on the baseline (afterany; slurm/train.sh hands the dependency over to its continuations).
export RUN_GROUP=post_distill   # slurm/train.sh writes to runs/$RUN_GROUP/<run>
set -euo pipefail
P=$1
case $P in 12) CB=0.883; CS=0.889 ;; 8) CB=0.879; CS=0.891 ;; *) echo "P must be 12 or 8"; exit 1 ;; esac
cd /mnt/data/ishant/TransReID
W=/mnt/data/ishant/TransReID/runs/encoder_distill/market_vit_b16_to_b${P}_e100/vit_b${P}_distilled.pth
[[ -f "$W" ]] || { echo "missing $W"; exit 1; }
COMMON=(SOLVER.MAX_EPOCHS 100 MODEL.DEVICE_ID "('0,1')" SOLVER.IMS_PER_BATCH 256 SOLVER.BASE_LR 0.032 SOLVER.SEED 42
        MODEL.PRETRAIN_PATH "$W" DATASETS.ROOT_DIR /mnt/data/ishant/datasets/ WANDB.PROJECT transreid-post-distill)
RB=market_vit_base_p${P}_post_distill; RS=market_vit_base_p${P}_post_distill_sie_jpm
mkdir -p runs/post_distill/$RB runs/post_distill/$RS
JB=$(CHAIN=1 sbatch --parsable --job-name=pd-mkt-p$P --gres=gpu:2 --cpus-per-task=16 --mem=96G \
  --output=runs/post_distill/$RB/slurm_%j.log slurm/train.sh $RB configs/Market/vit_base_p$P.yml "${COMMON[@]}" WANDB.CONTROL_MAP $CB)
echo "$RB: job $JB"
JS=$(CHAIN=1 sbatch --parsable --dependency=afterany:$JB --job-name=pd-mkt-p$P-sj --gres=gpu:2 --cpus-per-task=16 --mem=96G \
  --output=runs/post_distill/$RS/slurm_%j.log slurm/train.sh $RS configs/Market/vit_base_p$P.yml "${COMMON[@]}" \
  MODEL.JPM True MODEL.RE_ARRANGE True MODEL.SIE_CAMERA True MODEL.SIE_COE 3.0 WANDB.CONTROL_MAP $CS)
echo "$RS: job $JS (after $JB)"
