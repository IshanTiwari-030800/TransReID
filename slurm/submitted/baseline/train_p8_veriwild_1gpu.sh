#!/bin/bash
#SBATCH --job-name=veriwild-p8-patch
#SBATCH --output=runs/baseline/veriwild_p8_%j.log
#SBATCH --error=runs/baseline/veriwild_p8_%j.err
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32GB
#SBATCH --partition=debug
#SBATCH --gres=gpu:1

# =============================================================================
# Experiment: ViT-Base/8 (patch8, stride8), ImageNet-pretrained,
# trained on VeRi-Wild for 100 epochs. Matched against the other patch-size runs in
# every hyperparameter except patch size itself.
#
# Usage:
#   sbatch slurm/submitted/baseline/train_p8_veriwild.sh
# =============================================================================

set -euo pipefail

export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True

# --- Paths ---
PROJECT_DIR="$HOME/TransReID"

# --- Modules (match whatever `module avail` shows on this cluster) ---
module purge
module load python/3.11
module load rocm/6.2.4

# --- Environment ---
source "/apps/software/anaconda3/etc/profile.d/conda.sh"
conda activate TransReID
cd "$PROJECT_DIR"
mkdir -p logs

# --- Print job info ---
echo "============================================"
echo "Job ID:  $SLURM_JOB_ID"
echo "Run:     veriwild_p8"
echo "Node:    $(hostname)"
echo "Date:    $(date)"
python -c "import torch; print('GPU:', torch.cuda.get_device_name(0))"
echo "============================================"

python train.py \
    --config_file configs/VeriWild/vit_base_p8.yml \
    SOLVER.MAX_EPOCHS 100 \
    MODEL.DEVICE_ID "('0')" \
    SOLVER.RESUME True

echo "Done at $(date)"
