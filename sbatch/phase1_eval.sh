#!/bin/bash
#SBATCH --job-name=p1_eval
#SBATCH --partition=gpujl
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1:00:00
#SBATCH --output=logs/p1_eval_%j.out
#SBATCH --error=logs/p1_eval_%j.err

set -euo pipefail

PROJECT_ROOT="/home/huakanghui/code/HUGSIM_PostTrain"
HUGSIM_ROOT="/home/huakanghui/code/HUGSIM"

cd "$PROJECT_ROOT"
mkdir -p logs

export PATH="/home/huakanghui/.pixi/bin:$PATH"
eval "$(cd "$HUGSIM_ROOT" && pixi shell-hook)"
export PYTHONPATH="${PROJECT_ROOT}/links:${PROJECT_ROOT}:${PYTHONPATH:-}"
export NUMEXPR_MAX_THREADS=64

python scripts/eval/evaluate_all.py \
    --ckpt results/phase1_g_revised/checkpoint.pth \
    --split val \
    --ad_model uniad \
    --batch_size 64 \
    --num_workers 4 \
    --output results/phase1_g_revised/eval_val.csv

echo "Phase 1 evaluation complete."
