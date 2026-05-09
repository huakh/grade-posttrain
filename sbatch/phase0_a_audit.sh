#!/bin/bash
#SBATCH --job-name=p0_audit
#SBATCH --output=/home/huakanghui/code/HUGSIM_PostTrain/logs/p0_audit_%j.out
#SBATCH --error=/home/huakanghui/code/HUGSIM_PostTrain/logs/p0_audit_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --partition=gpujl
#SBATCH --chdir=/home/huakanghui/code/HUGSIM_PostTrain

# Phase 0-A: 全量审计 ~11000 回合 (纯 CPU, 含扩充数据集)
# 用法: sbatch sbatch/phase0_a_audit.sh
# 预计: ~4-6 小时

set -euo pipefail

echo "=== Phase 0-A: Full Audit ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node:   $(hostname)"
echo "Time:   $(date)"
echo ""

POSTTRAIN_ROOT=/home/huakanghui/code/HUGSIM_PostTrain
HUGSIM_ROOT=/home/huakanghui/code/HUGSIM

# 激活 HUGSIM pixi 环境 (需要 numpy, tqdm, matplotlib 等)
eval "$(cd "$HUGSIM_ROOT" && pixi shell-hook)"

export PYTHONPATH="${POSTTRAIN_ROOT}/links:${POSTTRAIN_ROOT}:${PYTHONPATH:-}"

echo "Scanning all episodes under links/outputs/simulation/ ..."
python "$POSTTRAIN_ROOT/scripts/phase0_a/audit.py" \
    --simulation_root links/outputs/simulation \
    --ad_models uniad,vad,ltf \
    --output_dir audit

echo ""
echo "=== Phase 0-A Done: $(date) ==="
echo "Check: cat audit/audit_failed.json | python -m json.tool | head"
