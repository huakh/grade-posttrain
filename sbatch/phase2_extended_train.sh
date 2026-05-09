#!/bin/bash
#SBATCH --job-name=p2_ext5ep
#SBATCH --partition=gpujl
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/p2_ext5ep_%j.out
#SBATCH --error=logs/p2_ext5ep_%j.err

set -euo pipefail
cd /home/huakanghui/code/HUGSIM_PostTrain
source setup_env.sh
mkdir -p logs

CKPT=results/phase2_replay_sft/checkpoint_last.pth
OUT_DIR=results/phase2_replay_sft

echo "=== T4: Phase 2 Extended Training (5 additional epochs) ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Resume from: $CKPT"
echo "Total epochs: 7 (2 existing + 5 new)"
echo "Start: $(date)"

python scripts/phase2/finetune_A.py \
    --epochs 7 \
    --batch_size 32 \
    --lr 1e-5 \
    --output_dir "$OUT_DIR" \
    --resume "$CKPT" \
    --fp16

echo "=== Extended Training Complete ==="
echo "End: $(date)"
echo "Checkpoints:"
ls -la "$OUT_DIR"/checkpoint_*.pth
