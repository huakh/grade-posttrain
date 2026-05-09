#!/bin/bash
#SBATCH --job-name=p2_train_smoke
#SBATCH --partition=gpujl
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=logs/p2_train_smoke_%j.out
#SBATCH --error=logs/p2_train_smoke_%j.err

set -euo pipefail
cd /home/huakanghui/code/HUGSIM_PostTrain
source setup_env.sh
mkdir -p logs results/phase2_replay_sft

echo "=== Phase 2 Training Smoke Test ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Start: $(date)"

python scripts/phase2/finetune_A.py \
    --smoke_test \
    --max_steps 5 \
    --batch_size 8 \
    --num_workers 2 \
    --ad_model uniad \
    --cache_dir cache/ \
    --teacher_pool_dir teacher_pool/ \
    --output_dir results/phase2_replay_sft/

echo "=== Smoke Test Complete ==="
echo "End: $(date)"
echo "Outputs:"
ls -la results/phase2_replay_sft/checkpoint_last.pth 2>/dev/null || echo "(no checkpoint)"
cat results/phase2_replay_sft/train_stats.json 2>/dev/null || echo "(no train_stats)"
cat results/phase2_replay_sft/dataset_summary.json 2>/dev/null || echo "(no dataset_summary)"
