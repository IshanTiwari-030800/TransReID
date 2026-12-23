#!/bin/bash
# SIE + JPM on VeRi-Wild, recipe of the existing VeRi-Wild SIE + JPM runs (/mnt/data/ishant/TransReID/runs/sie_jpm/
# veriwild_vit_base_p{16_s14,8}_sie_jpm: 3 GPUs, batch 384, lr 0.048, camera SIE (VeRi-Wild has no viewpoint labels),
# SIE_COE 3.0, JPM, RE_ARRANGE, SHIFT_NUM 8). ImageNet B/16 stride controls train 100 epochs; the re-aligned students
# train 150, the extra 50 epochs making up for their imperfect alignment to the teacher (as on VeRi-776).
#   veriwild_vit_base_p16_s12_sie_jpm_e100        : B/16 stride 12 (21x21 = 441 tokens, = B/12)
#   veriwild_vit_base_p16_s8_sie_jpm_e100         : B/16 stride 8 (31x31 = 961, ~ B/8's 1024)
#   veriwild_vit_base_p8_post_distill_sie_jpm_e150: re-aligned B/8 (veriwild_vit_b16_to_b8_e14)
# The re-aligned B/12 counterpart is submitted by submit_veriwild_p12_post_distill.sh once its stage 1 is done.
# Reference line = native B/8 + SIE + JPM, 85.5.
export RUN_GROUP=post_distill   # slurm/train.sh writes to runs/$RUN_GROUP/<run>
set -euo pipefail
cd /mnt/data/ishant/TransReID
W=/mnt/data/ishant/pretrained_weights/jx_vit_base_p16_224-80ecf9dd.pth
B8=/mnt/data/ishant/TransReID/runs/encoder_distill/veriwild_vit_b16_to_b8_e14/vit_b8_realigned.pth
[[ -f $B8 ]] || { echo "missing $B8"; exit 1; }
COMMON=(MODEL.DEVICE_ID "('0,1,2')" SOLVER.IMS_PER_BATCH 384 SOLVER.BASE_LR 0.048
        MODEL.JPM True MODEL.RE_ARRANGE True MODEL.SHIFT_NUM 8 MODEL.SIE_CAMERA True MODEL.SIE_COE 3.0
        DATASETS.ROOT_DIR /mnt/data/ishant/datasets/Veri-Wild/ WANDB.PROJECT transreid-post-distill WANDB.CONTROL_MAP 0.855)
sub() {  # sub <run> <job name> <config> [KEY VALUE ...]
  local run=$1 name=$2 config=$3; shift 3
  mkdir -p runs/post_distill/$run
  CHAIN=1 sbatch --job-name=$name --gres=gpu:3 --cpus-per-task=24 --mem=160G --output=runs/post_distill/$run/slurm_%j.log \
    slurm/train.sh $run $config "${COMMON[@]}" "$@"
}
sub veriwild_vit_base_p16_s12_sie_jpm_e100 pd-vw-b16s12-sj configs/VeriWild/vit_base_p16_control.yml \
  SOLVER.MAX_EPOCHS 100 MODEL.PRETRAIN_PATH $W MODEL.STRIDE_SIZE "[12, 12]"
sub veriwild_vit_base_p16_s8_sie_jpm_e100 pd-vw-b16s8-sj configs/VeriWild/vit_base_p16_control.yml \
  SOLVER.MAX_EPOCHS 100 MODEL.PRETRAIN_PATH $W MODEL.STRIDE_SIZE "[8, 8]" MODEL.GRAD_CHECKPOINT True
sub veriwild_vit_base_p8_post_distill_sie_jpm_e150 pd-vw-p8-sj configs/VeriWild/vit_base_p8.yml \
  SOLVER.MAX_EPOCHS 150 MODEL.PRETRAIN_PATH $B8
