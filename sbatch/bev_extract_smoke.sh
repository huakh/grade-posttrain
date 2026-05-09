#!/bin/bash
#SBATCH --job-name=bev_smoke
#SBATCH --partition=gpujl
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/bev_extract_smoke_%j.out
#SBATCH --error=logs/bev_extract_smoke_%j.err

set -euo pipefail
cd /home/huakanghui/code/HUGSIM_PostTrain
mkdir -p logs cache/bev_pooled_sidecar/uniad

echo "=== T7.1 Smoke Test: BEV Feature Extraction (2 episodes) ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Start: $(date)"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"

bash scripts/phase3/run_bev_extract.sh 0 train 0 2

echo ""
echo "=== Smoke Test Results ==="
echo "End: $(date)"
echo "Sidecar files created:"
ls -lh cache/bev_pooled_sidecar/uniad/*.pt 2>/dev/null || echo "(none)"

echo ""
echo "=== Quick Validation ==="
export PATH=$(echo $PATH | tr ':' '\n' | grep -v ".pixi" | tr '\n' ':' | sed 's/:$//')
source /home/huakanghui/miniconda3/etc/profile.d/conda.sh
conda activate uniad
python -c "
import torch, os
d = 'cache/bev_pooled_sidecar/uniad'
pts = sorted([f for f in os.listdir(d) if f.endswith('.pt')])
for f in pts:
    data = torch.load(os.path.join(d, f), map_location='cpu', weights_only=False)
    bev = data['bev_pooled']
    nz = (bev.abs().sum(dim=1) > 0).float().mean().item()
    has_nan = torch.isnan(bev).any().item()
    print(f'{f}: shape={bev.shape}, nonzero={nz:.2%}, has_nan={has_nan}')
" 2>&1
