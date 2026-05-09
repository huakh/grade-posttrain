#!/bin/bash
#SBATCH --job-name=p2_replay_full
#SBATCH --partition=gpujl
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/p2_replay_full_%j.out
#SBATCH --error=logs/p2_replay_full_%j.err

set -euo pipefail
cd /home/huakanghui/code/HUGSIM_PostTrain
source setup_env.sh
mkdir -p logs

echo "=== Phase 2 Full EgoSafetyShield Replay ==="
echo "Job ID: $SLURM_JOB_ID"
echo "All train scenes × {attack,standard} rollouts (expanded dataset, ~373 scenes total)"
echo "Start: $(date)"

python scripts/phase2/replay_expert.py \
    --full \
    --adv_levels attack,standard \
    --ad_model uniad \
    --cuda_id 0 \
    --cache_dir cache/ \
    --output_dir teacher_pool/

echo "=== Full Replay Complete ==="
echo "End: $(date)"
echo "Teacher pool ego_shield .pt files:"
find teacher_pool/ego_shield/ -name "*.pt" 2>/dev/null | wc -l
echo "Replay manifest:"
cat teacher_pool/replay_manifest.json 2>/dev/null || echo "(no replay manifest)"
echo "Teacher pool manifest:"
cat teacher_pool/manifest.json 2>/dev/null || echo "(no manifest)"
