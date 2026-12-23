#!/bin/bash
# Overnight disk guard for the MSMT17 chain (2026-11-03 01:3x, Ishant asleep): ONLY when /mnt/data quota free < 4 GB, MOVE (not delete)
# the resume files of MSMT17 runs that have already FINISHED to /tmp/ishant_parked_resume_files/ (local disk, outside the quota).
# Never touches running runs, final weights (ViT-B-16_60.pth / ViT-B-16_120.pth / transformer_best.pth / transformer_latest.pth) or encoders.
P=/tmp/ishant_parked_resume_files; R=/mnt/data/ishant/CLIP-ReID/runs; T=/mnt/data/ishant/TransReID/runs/post_distill
free_gb() { quota -w 2>/dev/null | awk '$1=="/dev/md0"{gsub(/\*/,"",$2); print int((209715200-$2)/1048576)}'; }
park() { mkdir -p "$P/$(basename "$(dirname "$1")")"; mv "$1" "$P/$(basename "$(dirname "$1")")/" && echo "$(date '+%b %d %H:%M') moved $1 -> $P/ (free was ${2} GB)"; }
while true; do
  f=$(free_gb)
  if [[ -n $f ]] && (( f < 4 )); then
    for d in $R/msmt17_clipreid_vit_b*_distill $R/msmt17_clipreid_vit_b*_distill_sie; do
      [[ -f $d/ViT-B-16_60.pth ]] && grep -q "Done at" $d/outside_slurm.log 2>/dev/null || continue
      for x in stage1_latest.pth stage2_latest.pth; do [[ -f $d/$x ]] && park $d/$x $f; done
    done
    for d in $T/msmt17_*_transreid_paper; do
      grep -q "Epoch 120 done" $d/train_log.txt 2>/dev/null && tail -1 "$(ls -t $d/outside_slurm.log 2>/dev/null | head -1)" | grep -q "(exit 0)" || continue
      [[ -f $d/checkpoint_latest.pth ]] && park $d/checkpoint_latest.pth $f
    done
  fi
  pgrep -f "transreid-post-distill/msmt17_chain.sh" >/dev/null || { echo "$(date '+%b %d %H:%M') chain finished: guard exits"; exit 0; }
  sleep 300
done
