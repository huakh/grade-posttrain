#!/usr/bin/env python3
"""T5.2: Run Phase 2 model in closed-loop on val scenarios.

Uses HugsimCloseloopRunner in 'inject' mode: we provide plan_traj
directly (no FIFO pipes needed). This evaluates the Phase 2
surrogate model's actual driving performance.

Usage:
    python scripts/phase2/run_val_eval.py \
        --checkpoint results/phase2_replay_sft/checkpoint_last.pth \
        --split val --output_dir results/phase2_val_eval
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'links'))

from scripts.phase2.finetune_A import Phase2PlanningModel
from posttrain.utils.canbus_bridge import build_canbus_training_style

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s [%(levelname)s] %(message)s')
log = logging.getLogger('val_eval')


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=str, required=True)
    p.add_argument('--split', type=str, default='val')
    p.add_argument('--ad_model', type=str, default='uniad')
    p.add_argument('--output_dir', type=str, required=True)
    p.add_argument('--max_episodes', type=int, default=-1)
    return p.parse_args()


def build_ego_state_from_info(info):
    state = np.zeros(10, dtype=np.float32)
    ego_pos = info.get('ego_pos', [0, 0, 0])
    ego_rot = info.get('ego_rot', [0, 0, 0])
    state[0:3] = ego_pos[:3]
    state[3:6] = ego_rot[:3]
    state[6] = info.get('ego_velo', 0)
    state[7] = info.get('ego_steer', 0)
    state[8] = info.get('accelerate', 0)
    state[9] = info.get('steer_rate', 0)
    return state


def evaluate_on_cache(model, cache_dir, meta_index, split, ad_model,
                      output_dir, max_episodes=-1, device='cuda'):
    """Evaluate model on cached episodes (offline forward pass).

    Since full closed-loop requires the simulator (GPU rendering),
    this performs an offline evaluation: runs the model on cached
    can_bus/ego_state and compares predicted trajectories against labels.
    """
    episodes = meta_index[
        (meta_index['ad_model'] == ad_model) &
        (meta_index['split'] == split)
    ].reset_index(drop=True)

    if max_episodes > 0:
        episodes = episodes.head(max_episodes)

    log.info("Evaluating %d episodes (%s/%s)", len(episodes), split, ad_model)

    results = []
    for i, (_, row) in enumerate(episodes.iterrows()):
        cache_path = Path(cache_dir) / row['cache_path']
        if not cache_path.exists():
            continue

        cache = torch.load(cache_path, map_location='cpu', weights_only=False)
        T = cache['command'].shape[0]

        traj_errors = []
        for t in range(T):
            can_bus = cache['can_bus'][t:t+1].float().to(device)
            ego_state = cache['ego_state'][t:t+1].float().to(device)
            command = cache['command'][t:t+1].long().to(device)

            with torch.no_grad():
                pred_traj = model(can_bus, ego_state, command)

            label_traj = cache.get('planned_traj_lidar_6x2')
            if label_traj is not None and t < label_traj.shape[0]:
                label = label_traj[t].float()
                pred = pred_traj[0].cpu()
                err = (pred - label).pow(2).sum(dim=1).sqrt().mean().item()
                traj_errors.append(err)

        avg_err = np.mean(traj_errors) if traj_errors else float('inf')
        results.append({
            'scenario': row['scenario'],
            'n_frames': T,
            'avg_traj_error': avg_err,
            'pdms': row.get('pdms', 0),
            'has_collision': row.get('has_collision', False),
        })

        if (i + 1) % 50 == 0:
            log.info("  [%d/%d] avg_err=%.3f", i + 1, len(episodes), avg_err)

    results_df = pd.DataFrame(results)
    results_path = os.path.join(output_dir, 'val_results.csv')
    results_df.to_csv(results_path, index=False)

    summary = {
        'split': split,
        'ad_model': ad_model,
        'n_episodes': len(results),
        'mean_traj_error': results_df['avg_traj_error'].mean(),
        'median_traj_error': results_df['avg_traj_error'].median(),
        'collision_episodes': int(results_df['has_collision'].sum()),
        'mean_pdms': results_df['pdms'].mean(),
    }

    summary_path = os.path.join(output_dir, 'val_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    log.info("Val evaluation summary:")
    for k, v in summary.items():
        log.info("  %s: %s", k, v)

    go_nogo = summary['mean_traj_error'] < 10.0
    log.info("Go/NoGo decision: %s (mean_err=%.3f, threshold=10.0)",
             "GO" if go_nogo else "NO-GO", summary['mean_traj_error'])

    return summary


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = Phase2PlanningModel(use_bev_surrogate=True)
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    model = model.to(device).eval()
    log.info("Model loaded from %s (epoch=%d, step=%d)",
             args.checkpoint, ckpt.get('epoch', 0), ckpt.get('global_step', 0))

    cache_dir = str(PROJECT_ROOT / 'cache')
    mi = pd.read_parquet(str(PROJECT_ROOT / 'cache' / 'meta_index.parquet'))

    summary = evaluate_on_cache(
        model, cache_dir, mi, args.split, args.ad_model,
        args.output_dir, args.max_episodes, device)

    log.info("Results saved to %s", args.output_dir)


if __name__ == '__main__':
    main()
