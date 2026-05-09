#!/bin/bash
#SBATCH --job-name=mosaic_pilot
#SBATCH --partition=gpujl
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/mosaic_pilot_%j.out
#SBATCH --error=logs/mosaic_pilot_%j.err

# MOSAIC pilot runs: domain partitioning + pilot training + scaling law fit + mixture optimize
# Produces: results/mosaic/mosaic_weights.pt
# Prereq: Phase 0 complete + Phase 2 teacher pool built
# Estimated: ~15-20h single GPU (12 domains x 5 fractions x ~15min each)

set -euo pipefail
cd /home/huakanghui/code/HUGSIM_PostTrain
source setup_env.sh
mkdir -p logs results/mosaic

echo "=== MOSAIC Pipeline ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node:   $(hostname)"
echo "Start:  $(date)"

python scripts/mosaic/run_mosaic_pipeline.py \
    --cache_dir cache/ \
    --teacher_pool_dir teacher_pool/ \
    --output_dir results/mosaic/ \
    --ad_model uniad \
    --budget_ratio 0.7 \
    --fractions 0.2 0.4 0.6 0.8 1.0 \
    --pilot_epochs 1 \
    --batch_size 32 \
    --lr 1e-5 \
    --num_workers 2 \
    --min_domain_size 200 \
    --greedy_batch_size 100

echo ""
echo "=== MOSAIC Pipeline Complete ==="
echo "End: $(date)"
echo "Outputs:"
ls -la results/mosaic/
echo ""
echo "Next: sbatch sbatch/phase2_train_mosaic.sh"
