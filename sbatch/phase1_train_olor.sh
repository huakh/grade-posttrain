#!/bin/bash
#SBATCH --job-name=p1_olor
#SBATCH --partition=gpujl
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=4:00:00
#SBATCH --output=logs/p1_olor_%j.out
#SBATCH --error=logs/p1_olor_%j.err

# Phase 1 G-revised training WITH OLOR weight rollback
# Baseline comparison: sbatch/phase1_train.sh (without --use_olor)

set -euo pipefail

PROJECT_ROOT="/home/huakanghui/code/HUGSIM_PostTrain"
HUGSIM_ROOT="/home/huakanghui/code/HUGSIM"

cd "$PROJECT_ROOT"
mkdir -p logs

export PATH="/home/huakanghui/.pixi/bin:$PATH"
eval "$(cd "$HUGSIM_ROOT" && pixi shell-hook)"
export PYTHONPATH="${PROJECT_ROOT}/links:${PROJECT_ROOT}:${PYTHONPATH:-}"
export NUMEXPR_MAX_THREADS=64

UNIAD_CKPT="${PROJECT_ROOT}/links/ad_clients/UniAD_SIM/ckpts/uniad_base_e2e.pth"

torchrun \
    --nproc_per_node=4 \
    --master_port=29501 \
    scripts/phase1/weighted_sft.py \
    --cache_dir "${PROJECT_ROOT}/cache" \
    --output_dir "${PROJECT_ROOT}/results/phase1_g_revised_olor" \
    --ckpt_path "$UNIAD_CKPT" \
    --ad_model uniad \
    --lr 1e-5 \
    --epochs 1 \
    --batch_size 32 \
    --weight_decay 0.01 \
    --num_workers 4 \
    --log_interval 50 \
    --seed 42 \
    --use_olor \
    --olor_max_rollback 5e-3 \
    --olor_min_rollback 0.0 \
    --olor_power 2.0

echo "Phase 1 + OLOR training complete. Outputs in results/phase1_g_revised_olor/"
