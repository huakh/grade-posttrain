#!/bin/bash
#SBATCH --job-name=p2_replay_pilot
#SBATCH --partition=gpujl
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=logs/p2_replay_pilot_%j.out
#SBATCH --error=logs/p2_replay_pilot_%j.err

set -euo pipefail
cd /home/huakanghui/code/HUGSIM_PostTrain
source setup_env.sh
mkdir -p logs

echo "=== Phase 2 Replay Pilot (EgoSafetyShield only) ==="
echo "Job ID: $SLURM_JOB_ID"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "Start: $(date)"

python scripts/phase2/replay_expert.py \
    --pilot \
    --n_pilot_scenes 5 \
    --adv_levels attack,standard \
    --ad_model uniad \
    --cuda_id 0 \
    --cache_dir cache/ \
    --output_dir teacher_pool/

echo "=== Pilot Complete ==="
echo "End: $(date)"
echo "Teacher pool .pt files:"
find teacher_pool/ego_shield/ -name "*.pt" 2>/dev/null | wc -l
echo "Replay manifest:"
cat teacher_pool/replay_manifest.json 2>/dev/null || echo "(no replay manifest yet)"
