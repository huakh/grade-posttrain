#!/bin/bash
#SBATCH --job-name=p2_train_full
#SBATCH --partition=gpujl
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=72:00:00
#SBATCH --output=logs/p2_train_full_%j.out
#SBATCH --error=logs/p2_train_full_%j.err

set -euo pipefail
cd /home/huakanghui/code/HUGSIM_PostTrain
source setup_env.sh
mkdir -p logs results/phase2_replay_sft

echo "=== Phase 2 Full Training ==="
echo "Job ID: $SLURM_JOB_ID"
echo "NOTE: Only submit after replay pilot + train smoke both pass"
echo "Start: $(date)"

torchrun --nproc_per_node=4 scripts/phase2/finetune_A.py \
    --epochs 2 \
    --batch_size 32 \
    --lr 1e-5 \
    --weight_decay 0.01 \
    --num_workers 4 \
    --ad_model uniad \
    --cache_dir cache/ \
    --teacher_pool_dir teacher_pool/ \
    --output_dir results/phase2_replay_sft/

echo "=== Full Training Complete ==="
echo "End: $(date)"
echo "Outputs:"
ls -la results/phase2_replay_sft/
cat results/phase2_replay_sft/train_stats.json 2>/dev/null || echo "(no train_stats)"
