#!/bin/bash
#SBATCH --job-name=bev_ext_val
#SBATCH --partition=gpujl
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=18:00:00
#SBATCH --output=logs/bev_extract_val_%j.out
#SBATCH --error=logs/bev_extract_val_%j.err

set -euo pipefail
cd /home/huakanghui/code/HUGSIM_PostTrain
mkdir -p logs cache/bev_pooled_sidecar/uniad

echo "=== T7.1: BEV Feature Extraction (val split) ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Start: $(date)"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
echo "Estimated: expanded dataset val split, ~5-8h at ~21s/episode"
echo ""

bash scripts/phase3/run_bev_extract.sh 0 val 0 -1

echo ""
echo "=== BEV Extraction Complete ==="
echo "End: $(date)"
N_FILES=$(ls cache/bev_pooled_sidecar/uniad/*.pt 2>/dev/null | wc -l)
echo "Sidecar files: $N_FILES"

echo ""
echo "=== Quick Validation ==="
export PATH=$(echo $PATH | tr ':' '\n' | grep -v ".pixi" | tr '\n' ':' | sed 's/:$//')
source /home/huakanghui/miniconda3/etc/profile.d/conda.sh
conda activate uniad
python -c "
import torch, os, random
d = 'cache/bev_pooled_sidecar/uniad'
pts = sorted([f for f in os.listdir(d) if f.endswith('.pt')])
print(f'Total sidecar files: {len(pts)}')
samples = random.sample(pts, min(5, len(pts)))
for f in samples:
    data = torch.load(os.path.join(d, f), map_location='cpu')
    bev = data['bev_pooled']
    nz = (bev.abs().sum(dim=1) > 0).float().mean().item()
    has_nan = torch.isnan(bev).any().item()
    print(f'  {f}: shape={bev.shape}, nonzero={nz:.2%}, nan={has_nan}')
" 2>&1
