#!/bin/bash
# One run per GPU (Ishant 2026-11-07): same recipe as run_msmt17_512x256_siejpm_seed1235.sh (which ran both on one GPU and
# hit a GPU memory access fault on slot 3). Arg: b8 | b16. SOLVER.RESUME True -> continues from checkpoint_latest.pth.
#   sbatch --job-name=msmt-512-sj-s1235-b8  --gres=gpu:1 --cpus-per-task=16 --mem=96G run_msmt17_512x256_siejpm_seed1235_single.sh b8
module purge; module load python/3.11; module load rocm/6.2.4
source /apps/software/anaconda3/etc/profile.d/conda.sh; conda activate TransReID
UU=(GPU-eb46644a8c5d4e1f GPU-d15214a684825ef4 GPU-671a6b2f23cd8ce6 GPU-6796b15664f9f25f
    GPU-17b7be1aa9004ca8 GPU-a5ff767c22fb3096 GPU-428ca7e1eef4565b GPU-9a4d4be11adce22a)
S=${SLURM_JOB_GPUS:-0}; export ROCR_VISIBLE_DEVICES=${UU[$S]} HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 GLOO_SOCKET_IFNAME=lo
echo "Job $SLURM_JOB_ID slot $S arg $1 $(date)"
freeport() { python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'; }
B=/mnt/data/ishant/TransReID; cd $B
COM=(--config_file configs/MSMT17/vit_transreid.yml MODEL.DEVICE_ID "('0')" SOLVER.EVAL_PERIOD 30 INPUT.SIZE_TRAIN "[512, 256]" INPUT.SIZE_TEST "[512, 256]"
     MODEL.GRAD_CHECKPOINT False DATASETS.ROOT_DIR /mnt/data/ishant/datasets/ WANDB.PROJECT MSMT17 WANDB.CONTROL_MAP 0.649 MODEL.DIST_TRAIN True SOLVER.RESUME True SOLVER.SEED 1235)
J=/mnt/data/ishant/pretrained_weights/jx_vit_base_p16_224-80ecf9dd.pth
run() { local name=$1; shift; local O=$B/runs/post_distill/$name; mkdir -p $O
  torchrun --nproc_per_node=1 --master_port $(freeport) train.py "${COM[@]}" "$@" OUTPUT_DIR $O >> $O/stdout.log 2>&1; echo "$name exit $? $(date)"; }
case $1 in
  b8)  run msmt17_vit_base_p8_post_distill_transreid_paper_512x256_seed1235 MODEL.TRANSFORMER_TYPE vit_base_patch8_224_TransReID MODEL.STRIDE_SIZE "[8, 8]" \
         MODEL.PRETRAIN_PATH /mnt/data/ishant/TransReID/runs/encoder_distill/msmt17_vit_b16_to_b8_e100/vit_b8_realigned.pth ;;
  b16) run msmt17_vit_base_p16_control_transreid_paper_512x256_seed1235 MODEL.PRETRAIN_PATH $J ;;
  *) echo "usage: $0 b8|b16"; exit 2 ;;
esac
