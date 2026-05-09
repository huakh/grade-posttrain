#!/bin/bash
#SBATCH --job-name=p1_g_revised
#SBATCH --partition=gpujl
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=4:00:00
#SBATCH --output=logs/p1_train_%j.out
#SBATCH --error=logs/p1_train_%j.err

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
    --master_port=29500 \
    scripts/phase1/weighted_sft.py \
    --cache_dir "${PROJECT_ROOT}/cache" \
    --output_dir "${PROJECT_ROOT}/results/phase1_g_revised" \
    --ckpt_path "$UNIAD_CKPT" \
    --ad_model uniad \
    --lr 1e-5 \
    --epochs 1 \
    --batch_size 32 \
    --weight_decay 0.01 \
    --num_workers 4 \
    --log_interval 50 \
    --seed 42

echo "Phase 1 training complete. Outputs in results/phase1_g_revised/"
