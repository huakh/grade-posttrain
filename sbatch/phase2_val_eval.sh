#!/bin/bash
#SBATCH --job-name=p2_val_eval
#SBATCH --partition=gpujl
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/p2_val_eval_%j.out
#SBATCH --error=logs/p2_val_eval_%j.err

set -euo pipefail
cd /home/huakanghui/code/HUGSIM_PostTrain
source setup_env.sh
mkdir -p logs results/phase2_val_eval

echo "=== T5.2: Phase 2 Closed-loop Val Evaluation ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Start: $(date)"

CKPT=results/phase2_replay_sft/checkpoint_last.pth

python scripts/phase2/run_val_eval.py \
    --checkpoint "$CKPT" \
    --split val \
    --ad_model uniad \
    --output_dir results/phase2_val_eval

echo "=== Val Evaluation Complete ==="
echo "End: $(date)"
