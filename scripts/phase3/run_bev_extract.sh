#!/bin/bash
# Shell wrapper for BEV extraction in UniAD conda environment.
# Usage: ./run_bev_extract.sh <cuda_id> <split> <start> <end>

set -euo pipefail

export PATH=$(echo $PATH | tr ':' '\n' | grep -v ".pixi" | tr '\n' ':' | sed 's/:$//')
source /home/huakanghui/miniconda3/etc/profile.d/conda.sh
conda activate uniad

export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=${1:-0}

POSTTRAIN_ROOT=/home/huakanghui/code/HUGSIM_PostTrain
UNIAD_ROOT=${POSTTRAIN_ROOT}/links/ad_clients/UniAD_SIM

cd ${UNIAD_ROOT}
export PYTHONPATH="${POSTTRAIN_ROOT}:${UNIAD_ROOT}:${PYTHONPATH:-}"

python ${POSTTRAIN_ROOT}/scripts/phase3/extract_bev_sidecar.py \
    --split "${2:-train}" \
    --start "${3:-0}" \
    --end "${4:--1}"
