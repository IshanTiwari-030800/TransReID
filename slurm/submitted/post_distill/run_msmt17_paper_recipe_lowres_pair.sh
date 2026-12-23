#!/bin/bash
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=debug
# MSMT17 low-res with the TransReID paper recipe, 120 epochs (Ishant 2026-11-11), two runs side by side on ONE GPU.
# Recipe = msmt17_vit_base_p16_control_paper_recipe (60.8 / 81.2): configs/MSMT17/vit_base.yml (SGD lr 0.008, batch 64,
# 120 ep, seed 1234), eval every 30 epochs. Only the model / input / initial weights / data root differ:
#   msmt17_xres_A_vit_b8_128x64_paper_recipe: B/8, stride 8, 128x64 train/test, init xres-realign stage1_A (no new stage 1)
#   msmt17_vit_base_p16_up_from_128x64_paper_recipe: B/16 at 256x128 on the 128x64-only images (upsampled by the model's
#     own resize), init ImageNet jx_vit, no alignment
#   sbatch --job-name=msmt-paper-lr --gres=gpu:1 --cpus-per-task=16 --mem=96G \
#          --output=/mnt/data/ishant/TransReID/runs/post_distill/msmt17_paper_recipe_lowres_pair_%j.log run_msmt17_paper_recipe_lowres_pair.sh
# Each run resumes from its own checkpoint_latest.pth; resubmit to continue.
export RUN_GROUP=post_distill   # slurm/train.sh writes to runs/$RUN_GROUP/<run>
B=/mnt/data/ishant/TransReID; cd $B
C=(configs/MSMT17/vit_base.yml MODEL.DEVICE_ID "('0')" SOLVER.MAX_EPOCHS 120 SOLVER.EVAL_PERIOD 30 WANDB.PROJECT MSMT17
   WANDB.CONTROL_MAP 0.610)
echo "Job $SLURM_JOB_ID slot ${SLURM_JOB_GPUS:-0} $(date)"
[[ -d /tmp/ishant_msmt17_128x64_only/MSMT17 ]] || { echo "missing /tmp/ishant_msmt17_128x64_only"; exit 1; }
run() { local r=$1 off=$2; shift 2; mkdir -p runs/post_distill/$r
  SLURM_JOB_ID=$((SLURM_JOB_ID + off)) MIN_FREE_GB=0 bash slurm/train.sh $r "${C[@]}" "$@" >> runs/post_distill/$r/slurm_${SLURM_JOB_ID}.log 2>&1
  if grep -q "Validation Results - Epoch: 120$" runs/post_distill/$r/train_log.txt; then
    rm -f -- runs/post_distill/$r/checkpoint_latest.pth runs/post_distill/$r/checkpoint_latest.pth.tmp   # keep transformer_best.pth (Ishant 2026-11-12)
    echo "$r done: $(grep -E 'mAP:|Rank-1 ' runs/post_distill/$r/train_log.txt | tail -2 | grep -oE '(mAP|Rank-1) *: *[0-9.]+%' | tr '\n' ' ') $(date)"
  else echo "$r did not finish $(date)"; fi; }
run msmt17_xres_A_vit_b8_128x64_paper_recipe 0 DATASETS.ROOT_DIR /mnt/data/ishant/datasets/ \
  MODEL.TRANSFORMER_TYPE vit_base_patch8_224_TransReID MODEL.STRIDE_SIZE "[8, 8]" INPUT.SIZE_TRAIN "[128, 64]" INPUT.SIZE_TEST "[128, 64]" \
  MODEL.PRETRAIN_PATH /mnt/data/ishant/xres-realign/runs/stage1_A/vit_b8_xres.pth &
run msmt17_vit_base_p16_up_from_128x64_paper_recipe 50000 DATASETS.ROOT_DIR /tmp/ishant_msmt17_128x64_only/ \
  MODEL.PRETRAIN_PATH /mnt/data/ishant/pretrained_weights/jx_vit_base_p16_224-80ecf9dd.pth &
wait; echo "Done at $(date)"
