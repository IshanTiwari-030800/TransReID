#!/bin/bash
# Reviewer control "same number of tokens, without smaller patches": ImageNet ViT-B/16 (16x16 patches) with overlapping
# patches (smaller stride) so its token grid matches ViT-B/12 / ViT-B/8, TransReID baseline (no SIE / JPM).
#   VeRi-776 256x256: stride 12 -> 21x21 = 441 tokens (= B/12); stride 8 -> 31x31 = 961 (closest to B/8's 32x32 = 1024)
#   Market   256x128: stride 12 -> 21x10 = 210 (= B/12);       stride 8 -> 31x15 = 465 (closest to B/8's 32x16 = 512)
# Fine-tuning recipe = that of our best re-aligned baseline on each dataset (veri_vit_base_p8_post_distill: 3 GPUs, batch
# 384, lr 0.048, 100 epochs; market_vit_base_p8_post_distill_verifit: 2 GPUs, batch 256, lr 0.032, 100 epochs, seed 42).
# Reference line (eval/control_mAP) = the re-aligned ViT-B/8 baseline: VeRi 81.4, Market 88.8.
export RUN_GROUP=post_distill   # slurm/train.sh writes to runs/$RUN_GROUP/<run>
set -euo pipefail
cd /mnt/data/ishant/TransReID
W=/mnt/data/ishant/pretrained_weights/jx_vit_base_p16_224-80ecf9dd.pth
VERI=(SOLVER.MAX_EPOCHS 100 MODEL.DEVICE_ID "('0,1,2')" SOLVER.IMS_PER_BATCH 384 SOLVER.BASE_LR 0.048
      DATASETS.ROOT_DIR /mnt/data/ishant/datasets/VeRI-776/ WANDB.CONTROL_MAP 0.814)
MARKET=(SOLVER.MAX_EPOCHS 100 MODEL.DEVICE_ID "('0,1')" SOLVER.IMS_PER_BATCH 256 SOLVER.BASE_LR 0.032 SOLVER.SEED 42
        DATASETS.ROOT_DIR /mnt/data/ishant/datasets/ WANDB.CONTROL_MAP 0.888)
sub() {  # sub <run> <job name> <GPUs> <config> [KEY VALUE ...]
  local run=$1 name=$2 n=$3 config=$4; shift 4
  mkdir -p runs/post_distill/$run
  CHAIN=1 sbatch --job-name=$name --gres=gpu:$n --cpus-per-task=$((8 * n)) --mem=$((48 * n))G --output=runs/post_distill/$run/slurm_%j.log \
    slurm/train.sh $run $config "$@" MODEL.PRETRAIN_PATH $W WANDB.PROJECT transreid-post-distill
}
if [[ "${1:-}" == veriwild ]]; then
  VW=(SOLVER.MAX_EPOCHS 100 MODEL.DEVICE_ID "('0,1')" SOLVER.IMS_PER_BATCH 256 SOLVER.BASE_LR 0.032
      DATASETS.ROOT_DIR /mnt/data/ishant/datasets/Veri-Wild/)
  sub veriwild_vit_base_p16_s12 pd-vw-b16s12 2 configs/VeriWild/vit_base_p16_control.yml "${VW[@]}" MODEL.STRIDE_SIZE "[12, 12]" WANDB.CONTROL_MAP 0.807
  sub veriwild_vit_base_p16_s8  pd-vw-b16s8  2 configs/VeriWild/vit_base_p16_control.yml "${VW[@]}" MODEL.STRIDE_SIZE "[8, 8]" MODEL.GRAD_CHECKPOINT True WANDB.CONTROL_MAP 0.825
  exit 0
fi
if [[ "${1:-}" == veri_orig ]]; then
  # 2026-10-25: VeRi-776 stride controls under the original 1-GPU TransReID recipe of /mnt/data/ishant/TransReID/runs/baseline/
  # veri_vit_base_p{16_control,12,8} (SGD, batch 128, lr 0.016, 100 epochs, warmup 5, steps 40 / 70, default seed;
  # B/16 79.1, resized B/12 79.4, resized B/8 80.0). Stride 8 with gradient checkpointing (same maths) to fit 1 GPU.
  ORIG=(SOLVER.MAX_EPOCHS 100 SOLVER.CHECKPOINT_PERIOD 100 MODEL.DEVICE_ID "('0')" SOLVER.IMS_PER_BATCH 128 SOLVER.BASE_LR 0.016
        DATASETS.ROOT_DIR /mnt/data/ishant/datasets/VeRI-776/)
  sub veri_vit_base_p16_s12_orig pd-veri-b16s12-o 1 configs/VeRi/vit_base_p16_control.yml "${ORIG[@]}" MODEL.STRIDE_SIZE "[12, 12]" WANDB.CONTROL_MAP 0.794
  sub veri_vit_base_p16_s8_orig  pd-veri-b16s8-o  1 configs/VeRi/vit_base_p16_control.yml "${ORIG[@]}" MODEL.STRIDE_SIZE "[8, 8]" MODEL.GRAD_CHECKPOINT True WANDB.CONTROL_MAP 0.800
  exit 0
fi
sub market_vit_base_p16_s12 pd-mkt-b16s12 2 configs/Market/vit_base_p16_control.yml "${MARKET[@]}" MODEL.STRIDE_SIZE "[12, 12]"
sub market_vit_base_p16_s8  pd-mkt-b16s8  2 configs/Market/vit_base_p16_control.yml "${MARKET[@]}" MODEL.STRIDE_SIZE "[8, 8]"
sub veri_vit_base_p16_s12   pd-veri-b16s12 3 configs/VeRi/vit_base_p16_control.yml "${VERI[@]}" MODEL.STRIDE_SIZE "[12, 12]"
sub veri_vit_base_p16_s8    pd-veri-b16s8  3 configs/VeRi/vit_base_p16_control.yml "${VERI[@]}" MODEL.STRIDE_SIZE "[8, 8]"

# 2026-10-22: second seed of the stride-12 Market control (SOLVER.SEED 1234, the TransReID default; first run seed 42):
#   run market_vit_base_p16_s12_seed1234, otherwise identical to market_vit_base_p16_s12 above.

# 2026-10-22: VeRi-Wild (256x256) stride controls, recipe of the VeRi-Wild B/16 / B/12 / B/8 controls
# (/mnt/data/ishant/TransReID/runs/baseline/veriwild_vit_base_p{16_control,12,8}_ddp2: 2 GPUs, batch 256, lr 0.032, 100 epochs,
# default seed). Compare stride 12 (21x21 = 441) with B/12 (80.71 small-split mAP) and stride 8 (31x31 = 961) with B/8
# (82.49; re-aligned B/8 queued). Split evals (small / medium / large) with tools/eval_veriwild_splits.py afterwards.
#   ./submit_stride_controls.sh veriwild
