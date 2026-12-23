#!/bin/bash
# Market-1501 post-distill SIE + JPM from the best-aligned Market encoders (Market-test cosine): exactly
# submit_market_post_distill_sie_jpm_lr024_e150.sh (1 GPU, batch 128, lr 0.024, 150 epochs, camera SIE, SIE_COE 3.0, JPM,
# RE_ARRANGE, seed 42) with only the encoder changed:
#   p12: market_vit_b16_to_b12_e150_lr3e-4_pad (0.919; e100 encoder 0.848), trained on the zero-padded 264x132 input, so
#        MODEL.PAD_TO_PATCH True (input padded 256x128 -> 264x132, 22x11 grid = the encoder's)
#   p8 : market_vit_b16_to_b8_e300 (0.930; e100 encoder 0.919)
# Loaded through symlinks without 'distilled' in the name (TransReID's load_param). Reference line = from-scratch SIE + JPM:
# p12 88.9, p8 89.1.
export RUN_GROUP=post_distill   # slurm/train.sh writes to runs/$RUN_GROUP/<run>
set -euo pipefail
cd /mnt/data/ishant/TransReID
E=/mnt/data/ishant/TransReID/runs/encoder_distill
for P in 12 8; do
  case $P in
    12) C=0.889; D=$E/market_vit_b16_to_b12_e150_lr3e-4_pad; RUN=market_vit_base_p12_post_distill_pad_sie_jpm_lr024_e150; EXTRA=(MODEL.PAD_TO_PATCH True) ;;
    8)  C=0.891; D=$E/market_vit_b16_to_b8_e300; RUN=market_vit_base_p8_post_distill_e300enc_sie_jpm_lr024_e150; EXTRA=() ;;
  esac
  [[ -f $D/vit_b${P}_distilled.pth ]] || { echo "missing $D/vit_b${P}_distilled.pth"; exit 1; }
  ln -sf vit_b${P}_distilled.pth $D/vit_b${P}_realigned.pth
  mkdir -p runs/post_distill/$RUN
  CHAIN=1 sbatch --job-name=pd-mkt-p$P-best-sj150 --gres=gpu:1 --cpus-per-task=8 --mem=64G --output=runs/post_distill/$RUN/slurm_%j.log \
    slurm/train.sh $RUN configs/Market/vit_base_p$P.yml \
    SOLVER.MAX_EPOCHS 150 MODEL.DEVICE_ID "('0')" SOLVER.IMS_PER_BATCH 128 SOLVER.BASE_LR 0.024 SOLVER.SEED 42 \
    MODEL.JPM True MODEL.RE_ARRANGE True MODEL.SIE_CAMERA True MODEL.SIE_COE 3.0 "${EXTRA[@]}" \
    MODEL.PRETRAIN_PATH $D/vit_b${P}_realigned.pth DATASETS.ROOT_DIR /mnt/data/ishant/datasets/ \
    WANDB.PROJECT transreid-post-distill WANDB.CONTROL_MAP $C
done
