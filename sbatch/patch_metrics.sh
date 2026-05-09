#!/bin/bash
#SBATCH --job-name=patch_metrics
#SBATCH --partition=gpujl
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/patch_metrics_%j.out
#SBATCH --error=logs/patch_metrics_%j.err

set -euo pipefail
cd /home/huakanghui/code/HUGSIM_PostTrain
source setup_env.sh
mkdir -p logs

echo "=== T3: Patch per_step_metrics ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Start: $(date)"

python scripts/debug/patch_per_step_metrics.py

echo "=== Patch Complete ==="
echo "End: $(date)"
