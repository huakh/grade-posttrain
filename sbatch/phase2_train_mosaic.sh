#!/bin/bash
#SBATCH --job-name=p2_mosaic
#SBATCH --partition=gpujl
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=72:00:00
#SBATCH --output=logs/p2_mosaic_%j.out
#SBATCH --error=logs/p2_mosaic_%j.err

# Phase 2 training with MOSAIC-optimized sampling weights
# Prereq: sbatch/mosaic_pilot.sh completed -> results/mosaic/mosaic_weights.pt exists

set -euo pipefail
cd /home/huakanghui/code/HUGSIM_PostTrain
source setup_env.sh
mkdir -p logs results/phase2_mosaic

echo "=== Phase 2 Training (MOSAIC) ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node:   $(hostname)"
echo "Start:  $(date)"

WEIGHTS=results/mosaic/mosaic_weights.pt
if [ ! -f "$WEIGHTS" ]; then
    echo "ERROR: $WEIGHTS not found. Run sbatch/mosaic_pilot.sh first."
    exit 1
fi

torchrun --nproc_per_node=4 scripts/phase2/finetune_A.py \
    --use_mosaic \
    --mosaic_weights "$WEIGHTS" \
    --epochs 2 \
    --batch_size 32 \
    --lr 1e-5 \
    --weight_decay 0.01 \
    --num_workers 4 \
    --ad_model uniad \
    --cache_dir cache/ \
    --teacher_pool_dir teacher_pool/ \
    --output_dir results/phase2_mosaic/

echo ""
echo "=== Phase 2 MOSAIC Training Complete ==="
echo "End: $(date)"
echo "Outputs:"
ls -la results/phase2_mosaic/
cat results/phase2_mosaic/train_stats.json 2>/dev/null || echo "(no train_stats)"
