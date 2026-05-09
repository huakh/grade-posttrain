#!/bin/bash
#SBATCH --job-name=bev_vm
#SBATCH --partition=gpujl
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/bev_verify_merge_%j.out
#SBATCH --error=logs/bev_verify_merge_%j.err

set -euo pipefail
cd /home/huakanghui/code/HUGSIM_PostTrain
mkdir -p logs

echo "=== T7.2: BEV Sidecar Verification + Merge ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Start: $(date)"

source setup_env.sh
python scripts/phase3/verify_merge_bev_sidecar.py

echo ""
echo "=== Done ==="
echo "End: $(date)"
