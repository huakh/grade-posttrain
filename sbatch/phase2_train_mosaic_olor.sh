#!/bin/bash
#SBATCH --job-name=p2_mosaic_olor
#SBATCH --partition=gpujl
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=72:00:00
#SBATCH --output=logs/p2_mosaic_olor_%j.out
#SBATCH --error=logs/p2_mosaic_olor_%j.err

# Phase 2 training with MOSAIC-optimized sampling + OLOR weight rollback
# Prereq: mosaic_weights.pt from sbatch/mosaic_pilot.sh
# Baseline comparison: sbatch/phase2_train_mosaic.sh (without --use_olor)

set -euo pipefail
cd /home/huakanghui/code/HUGSIM_PostTrain
source setup_env.sh
mkdir -p logs results/phase2_mosaic_olor

echo "=== Phase 2 + MOSAIC + OLOR Training ==="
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
    --output_dir results/phase2_mosaic_olor/ \
    --use_olor \
    --olor_max_rollback 5e-3 \
    --olor_min_rollback 0.0 \
    --olor_power 2.0

echo ""
echo "=== Phase 2 + MOSAIC + OLOR Training Complete ==="
echo "End: $(date)"
echo "Outputs:"
ls -la results/phase2_mosaic_olor/
cat results/phase2_mosaic_olor/train_stats.json 2>/dev/null || echo "(no train_stats)"
