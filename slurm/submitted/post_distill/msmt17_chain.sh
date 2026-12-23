#!/bin/bash
# MSMT17 chain on GPU slot 3, outside Slurm (Ishant, 2026-11-02/03): two lanes, B/12 and B/8, at most 2 runs on the GPU at a time:
#  CLIP-ReID B/P (running) -> TransReID SIE + JPM B/P (B/12 padded) -> CLIP-ReID SIE B/P
# Phase 2 recipe = TransReID paper's MSMT17 SIE+JPM config (configs/MSMT17/vit_transreid.yml): SGD, batch 64, lr 0.008, 120 epochs,
#   seed 1234, camera SIE 3.0, JPM, RE_ARRANGE, on the MSMT17-aligned encoders; line = the paper's MSMT17 64.9.
# Phase 3 recipe = configs/person/vit_clipreid_p{12,8}_distill_sie.yml (camera SIE 1.0; CLIP-ReID has no JPM) on the MSMT17 CLIP encoders.
# A run that does not finish cleanly is restarted once (both resume from their checkpoints).
export RUN_GROUP=post_distill   # slurm/train.sh writes to runs/$RUN_GROUP/<run>
module purge; module load python/3.11; module load rocm/6.2.4
source /apps/software/anaconda3/etc/profile.d/conda.sh; conda activate TransReID
UU=(GPU-eb46644a8c5d4e1f GPU-d15214a684825ef4 GPU-671a6b2f23cd8ce6 GPU-6796b15664f9f25f GPU-17b7be1aa9004ca8 GPU-a5ff767c22fb3096 GPU-428ca7e1eef4565b GPU-9a4d4be11adce22a)
D=(DATASETS.NAMES msmt17 DATASETS.ROOT_DIR /mnt/data/ishant/datasets/)
TE=/mnt/data/ishant/TransReID; CE=/mnt/data/ishant/CLIP-encoder-distill; TP=/mnt/data/ishant/TransReID
UU3=${UU[3]}; R=/mnt/data/ishant/CLIP-ReID/runs; W=$TE/runs/encoder_distill
log() { echo "$(date '+%b %d %H:%M') $*"; }
tr_sj() {  # tr_sj <P> : TransReID SIE+JPM, the paper's MSMT17 recipe (configs/MSMT17/vit_transreid.yml), on GPU 3
  # Paper recipe (Ishant 2026-11-02 23:3x): SGD, batch 64, lr 0.008, 120 epochs, seed 1234, camera SIE 3.0, JPM, RE_ARRANGE.
  # Only backbone (patch/stride), init = MSMT17-realigned encoder, B/12 padding, device and eval every 30 (reported: epoch 120) differ.
  local P=$1 run extra
  if [[ $P == 12 ]]; then run=msmt17_vit_base_p12_post_distill_pad_transreid_paper; extra=(MODEL.PAD_TO_PATCH True MODEL.PRETRAIN_PATH $W/msmt17_vit_b16_to_b12_e100_pad/vit_b12_realigned.pth)
  else run=msmt17_vit_base_p8_post_distill_transreid_paper; ln -sfn vit_b8_distilled.pth $W/msmt17_vit_b16_to_b8_e100/vit_b8_realigned.pth
       extra=(MODEL.PRETRAIN_PATH $W/msmt17_vit_b16_to_b8_e100/vit_b8_realigned.pth); fi
  mkdir -p $TP/runs/post_distill/$run
  for try in 1 2; do
    MIN_FREE_GB=0 SLURM_JOB_GPUS=3 SLURM_JOB_ID=$((93000 + P)) bash $TP/slurm/train.sh $run configs/MSMT17/vit_transreid.yml \
      MODEL.TRANSFORMER_TYPE vit_base_patch${P}_224_TransReID MODEL.STRIDE_SIZE "[$P, $P]" MODEL.DEVICE_ID "('0')" \
      DATASETS.ROOT_DIR /mnt/data/ishant/datasets/ SOLVER.EVAL_PERIOD 30 "${extra[@]}" \
      WANDB.PROJECT MSMT17 WANDB.CONTROL_MAP 0.649 >> $TP/runs/post_distill/$run/outside_slurm.log 2>&1
    rc=$?; log "TransReID SIE+JPM (paper recipe) B/$P try $try exit $rc"; (( rc == 0 )) && break
  done
}
clip_sie() {  # clip_sie <P> : CLIP-ReID SIE on GPU 3
  local P=$1 O=$R/msmt17_clipreid_vit_b$1_distill_sie; mkdir -p $O
  for try in 1 2; do
    ( export ROCR_VISIBLE_DEVICES=$UU3 HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8; cd /mnt/data/ishant/CLIP-ReID-master
      python train_clipreid.py --config_file configs/person/vit_clipreid_p${P}_distill_sie.yml \
        MODEL.CLIP_WEIGHT $CE/runs/msmt17_clip_b16_to_b${P}_e120/clip_ViT-B-8_distilled.pt "${D[@]}" OUTPUT_DIR $O \
        SOLVER.RESUME $([[ $try == 1 ]] && echo False || echo True) WANDB.PROJECT MSMT17 WANDB.NAME msmt17_clipreid_vit_b${P}_distill_sie ) >> $O/outside_slurm.log 2>&1
    rc=$?; log "CLIP-ReID SIE B/$P try $try exit $rc"; (( rc == 0 )) && break
  done
}
lane() {  # lane <P>: wait for CLIP-ReID B/<P>, then TransReID SIE+JPM B/<P>, then CLIP-ReID SIE B/<P>  (Ishant 2026-11-03 00:2x)
  local P=$1
  until grep -q "Done at" $R/msmt17_clipreid_vit_b${P}_distill/outside_slurm.log 2>/dev/null; do sleep 60; done
  log "CLIP-ReID B/$P done -> TransReID SIE+JPM B/$P"; tr_sj $P
  log "TransReID SIE+JPM B/$P done -> CLIP-ReID SIE B/$P"; clip_sie $P
  log "lane B/$P done"
}
log "chain start (two lanes on GPU 3, at most 2 runs at a time)"
lane 12 & lane 8 & wait
python3 /mnt/data/ishant/TransReID/tools/msmt17_results.py > /mnt/data/ishant/TransReID/runs/post_distill/msmt17_results.md 2>&1
log "chain done: results in runs/post_distill/msmt17_results.md"
