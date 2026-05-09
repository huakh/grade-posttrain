#!/bin/bash
#SBATCH --job-name=p0_cache
#SBATCH --output=/home/huakanghui/code/HUGSIM_PostTrain/logs/p0_cache_%j.out
#SBATCH --error=/home/huakanghui/code/HUGSIM_PostTrain/logs/p0_cache_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=8:00:00
#SBATCH --partition=gpujl
#SBATCH --chdir=/home/huakanghui/code/HUGSIM_PostTrain

# Phase 0-B: 构建 Cache (纯 CPU, 需要 torch + pyarrow)
# 前提: audit/meta_index.csv + audit/label_recovery_policy.json 都存在
# 用法: sbatch sbatch/phase0_b_build_cache.sh
# 预计: ~3-5 小时

set -euo pipefail

echo "=== Phase 0-B: Build Cache ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node:   $(hostname)"
echo "Time:   $(date)"
echo ""

POSTTRAIN_ROOT=/home/huakanghui/code/HUGSIM_PostTrain
HUGSIM_ROOT=/home/huakanghui/code/HUGSIM

# 激活 HUGSIM pixi 环境 (需要 torch, pyarrow, scipy 等)
eval "$(cd "$HUGSIM_ROOT" && pixi shell-hook)"

export PYTHONPATH="${POSTTRAIN_ROOT}/links:${POSTTRAIN_ROOT}:${PYTHONPATH:-}"

# 前置检查
if [ ! -f "$POSTTRAIN_ROOT/audit/meta_index.csv" ]; then
    echo "ERROR: audit/meta_index.csv not found. Run phase0_a_audit first."
    exit 1
fi
if [ ! -f "$POSTTRAIN_ROOT/audit/label_recovery_policy.json" ]; then
    echo "WARNING: label_recovery_policy.json not found, will default to teacher_rerun_only."
fi

echo "Building cache from audited episodes ..."
python "$POSTTRAIN_ROOT/scripts/phase0_bc/build_cache.py" \
    --simulation_root links/outputs/simulation \
    --audit_dir audit \
    --output_dir cache \
    --label_policy audit/label_recovery_policy.json

echo ""
echo "=== Phase 0-B Done: $(date) ==="
echo "Check: find cache/frames -name '*.pt' | wc -l"
