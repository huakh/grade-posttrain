#!/usr/bin/env python3
"""Phase 2 thin pipe client for closed-loop evaluation.

Reads (obs, info) from FIFO obs_pipe, runs Phase2PlanningModel
(BEV surrogate), and writes plan_traj (6,2) to plan_pipe.

Usage:
    python scripts/phase2/phase2_e2e.py \
        --checkpoint results/phase2_replay_sft/checkpoint_last.pth \
        --output <episode_output_dir>
"""

import argparse
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'links'))

from scripts.phase2.finetune_A import Phase2PlanningModel
from posttrain.utils.canbus_bridge import build_canbus_training_style


def parse_args():
    p = argparse.ArgumentParser(description='Phase 2 Closed-loop Client')
    p.add_argument('--checkpoint', type=str, required=True)
    p.add_argument('--output', type=str, required=True)
    p.add_argument('--cuda_id', type=str, default='0')
    return p.parse_args()


def build_ego_state_from_info(info):
    """Construct 10-dim ego_state from closed-loop info dict."""
    ego_pos = info.get('ego_pos', [0, 0, 0])
    ego_rot = info.get('ego_rot', [0, 0, 0])
    state = np.zeros(10, dtype=np.float32)
    state[0:3] = ego_pos[:3]
    state[3:6] = ego_rot[:3]
    state[6] = info.get('ego_velo', 0)
    state[7] = info.get('ego_steer', 0)
    state[8] = info.get('accelerate', 0)
    state[9] = info.get('steer_rate', 0)
    return state


def main():
    args = parse_args()
    device = torch.device(f'cuda:{args.cuda_id}'
                          if torch.cuda.is_available() else 'cpu')

    model = Phase2PlanningModel(use_bev_surrogate=True)
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    model = model.to(device).eval()
    print(f"[phase2_e2e] Model loaded from {args.checkpoint}")
    print(f"[phase2_e2e] Epoch={ckpt.get('epoch')}, Step={ckpt.get('global_step')}")

    os.makedirs(args.output, exist_ok=True)
    obs_pipe = os.path.join(args.output, 'obs_pipe')
    plan_pipe = os.path.join(args.output, 'plan_pipe')
    if not os.path.exists(obs_pipe):
        os.mkfifo(obs_pipe)
    if not os.path.exists(plan_pipe):
        os.mkfifo(plan_pipe)

    print('[phase2_e2e] Ready for receiving')
    cnt = 0

    while True:
        with open(obs_pipe, "rb") as pipe:
            raw_data = pickle.loads(pipe.read())

        if raw_data == 'Done':
            print('[phase2_e2e] Received Done signal, exiting.')
            break

        obs, info = raw_data

        can_bus_np, _ = build_canbus_training_style(info)
        ego_state_np = build_ego_state_from_info(info)
        command_val = info.get('command', 0)
        if command_val is None:
            command_val = 0

        can_bus = torch.from_numpy(can_bus_np).float().unsqueeze(0).to(device)
        ego_state = torch.from_numpy(ego_state_np).float().unsqueeze(0).to(device)
        command = torch.tensor([int(command_val)], dtype=torch.long, device=device)

        with torch.no_grad():
            pred_traj = model(can_bus, ego_state, command)

        plan_traj = pred_traj[0].cpu().numpy()

        with open(plan_pipe, "wb") as pipe:
            pipe.write(pickle.dumps(plan_traj))

        if cnt % 20 == 0:
            print(f'[phase2_e2e] Step {cnt}: traj_range='
                  f'[{plan_traj.min():.2f}, {plan_traj.max():.2f}]')
        cnt += 1

    print(f'[phase2_e2e] Finished after {cnt} steps.')


if __name__ == '__main__':
    main()
