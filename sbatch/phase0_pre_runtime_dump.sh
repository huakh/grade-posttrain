#!/bin/bash
#SBATCH --job-name=p0_pre_dump
#SBATCH --output=/home/huakanghui/code/HUGSIM_PostTrain/logs/p0_pre_dump_%j.out
#SBATCH --error=/home/huakanghui/code/HUGSIM_PostTrain/logs/p0_pre_dump_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=8:00:00
#SBATCH --partition=gpujl
#SBATCH --chdir=/home/huakanghui/code/HUGSIM_PostTrain

# Phase 0-Pre: 运行时采集 120 回合 (需要 GPU + AD 客户端)
# 用法: sbatch sbatch/phase0_pre_runtime_dump.sh
# 预计: ~4-6 小时

set -euo pipefail

echo "=== Phase 0-Pre: Runtime Dump ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node:   $(hostname)"
echo "GPU:    $CUDA_VISIBLE_DEVICES"
echo "Time:   $(date)"
echo ""

POSTTRAIN_ROOT=/home/huakanghui/code/HUGSIM_PostTrain
HUGSIM_ROOT=/home/huakanghui/code/HUGSIM

# 激活 HUGSIM pixi 环境
eval "$(cd "$HUGSIM_ROOT" && pixi shell-hook)"

# 设置 PYTHONPATH
export PYTHONPATH="${POSTTRAIN_ROOT}/links:${POSTTRAIN_ROOT}:${PYTHONPATH:-}"

echo "PYTHONPATH set, running runtime_dump.py ..."
python "$POSTTRAIN_ROOT/scripts/phase0_pre/runtime_dump.py" \
    --hugsim_root "$HUGSIM_ROOT" \
    --posttrain_root "$POSTTRAIN_ROOT" \
    --n_scenes 20 \
    --seed 42 \
    --cuda_id "${CUDA_VISIBLE_DEVICES%%,*}" \
    --output_dir audit/raw_plan_dump

echo ""
echo "=== Phase 0-Pre Done: $(date) ==="
