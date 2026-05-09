#!/usr/bin/env python3
"""Phase 0-Pre Step 3: Offline analysis of raw (6,2) vs recovered (6,2) L2 error.

Reads the 120-episode raw plan dump and compares the raw ego/LiDAR (6,2)
trajectories against inverse-transformed disk (5,3) global trajectories.
Outputs label_recovery_policy.json and raw_plan_dump_report.json.

Usage:
    python scripts/phase0_pre/analyze_label_recovery.py \
        --dump_dir audit/raw_plan_dump \
        --simulation_root links/outputs/simulation \
        --output_dir audit
"""

import argparse
import json
import math
import os
import pickle
import sys
from collections import defaultdict
from datetime import datetime

import numpy as np

POSTTRAIN_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(POSTTRAIN_ROOT, 'links'))
sys.path.insert(0, POSTTRAIN_ROOT)


def inverse_transform_global_to_ego(global_traj_5x3, ego_box):
    """Inverse of traj_transform_to_global: (5,3) global -> (5,2) ego.

    global_traj_5x3: list of (x, y, yaw) in global frame
    ego_box: (x, y, z, w, l, h, yaw) of ego vehicle

    Returns: ndarray (5, 2) in ego/LiDAR frame
    """
    ego_x, ego_y = ego_box[0], ego_box[1]
    ego_yaw = ego_box[6]

    cos_yaw = math.cos(-ego_yaw)
    sin_yaw = math.sin(-ego_yaw)

    ego_points = []
    for gx, gy, _gyaw in global_traj_5x3:
        dx = gx - ego_x
        dy = gy - ego_y
        local_x = dx * cos_yaw - dy * sin_yaw
        local_y = dx * sin_yaw + dy * cos_yaw
        ego_points.append([-local_y, local_x])

    return np.array(ego_points)


def interpolate_5to6(points_5x2):
    """Interpolate 5 points to 6 by linear extension from last segment."""
    if len(points_5x2) < 2:
        return points_5x2
    last_delta = points_5x2[-1] - points_5x2[-2]
    extra_point = points_5x2[-1] + last_delta
    return np.vstack([points_5x2, extra_point[np.newaxis, :]])


def load_episode_data(source_dir):
    """Load data.pkl and infos.pkl from a simulation episode directory."""
    data_path = os.path.join(source_dir, 'data.pkl')
    infos_path = os.path.join(source_dir, 'infos.pkl')

    with open(data_path, 'rb') as f:
        data = pickle.load(f)
    with open(infos_path, 'rb') as f:
        infos = pickle.load(f)

    frames = data[0]['frames'] if isinstance(data, list) else data['frames']
    return frames, infos


def analyze_episode(raw_dump_dir, source_episode_dir):
    """Analyze one episode: compare raw (6,2) dumps vs disk (5,3) recovery.

    Returns dict of per-frame L2 errors and per-step errors.
    """
    frames, infos = load_episode_data(source_episode_dir)

    raw_files = sorted([
        f for f in os.listdir(raw_dump_dir)
        if f.endswith('.pkl') and f[:-4].isdigit()
    ])

    all_l2 = []
    per_step_errors = defaultdict(list)
    n_frames_compared = 0

    for raw_file in raw_files:
        frame_idx = int(raw_file[:-4])
        if frame_idx >= len(frames) or frame_idx >= len(infos):
            continue

        raw_path = os.path.join(raw_dump_dir, raw_file)
        with open(raw_path, 'rb') as f:
            raw_62 = pickle.load(f)

        if not isinstance(raw_62, np.ndarray) or raw_62.shape != (6, 2):
            continue

        frame_data = frames[frame_idx]
        disk_traj = frame_data['planned_traj']['traj']
        if isinstance(disk_traj, list):
            disk_53 = np.array(disk_traj)
        else:
            disk_53 = disk_traj

        if disk_53.ndim != 2 or disk_53.shape[1] != 3:
            continue

        ego_box = frame_data.get('ego_box', infos[frame_idx].get('ego_box')
                  if isinstance(infos[frame_idx], dict) else None)

        recovered_5x2 = inverse_transform_global_to_ego(disk_53, ego_box)
        recovered_6x2 = interpolate_5to6(recovered_5x2)

        n_compare = min(len(raw_62), len(recovered_6x2))
        l2_per_point = np.linalg.norm(
            raw_62[:n_compare] - recovered_6x2[:n_compare], axis=-1)

        all_l2.extend(l2_per_point.tolist())
        for step_idx, err in enumerate(l2_per_point):
            per_step_errors[step_idx].append(err)

        n_frames_compared += 1

    return {
        'all_l2': all_l2,
        'per_step_errors': {k: v for k, v in per_step_errors.items()},
        'n_frames_compared': n_frames_compared,
    }


def compute_statistics(all_l2, per_step_errors):
    """Compute summary statistics for the L2 error distribution."""
    if not all_l2:
        return {}

    arr = np.array(all_l2)
    stats = {
        'global_mean': float(np.mean(arr)),
        'global_std': float(np.std(arr)),
        'global_p50': float(np.percentile(arr, 50)),
        'global_p90': float(np.percentile(arr, 90)),
        'global_p95': float(np.percentile(arr, 95)),
        'global_p99': float(np.percentile(arr, 99)),
        'global_max': float(np.max(arr)),
        'n_samples': len(arr),
    }

    step_stats = {}
    for step_idx in sorted(per_step_errors.keys()):
        step_arr = np.array(per_step_errors[step_idx])
        step_stats[f'step_{step_idx}'] = {
            'mean': float(np.mean(step_arr)),
            'p50': float(np.percentile(step_arr, 50)),
            'p95': float(np.percentile(step_arr, 95)),
            'p99': float(np.percentile(step_arr, 99)),
            'n': len(step_arr),
        }
    stats['per_step'] = step_stats

    return stats


def determine_policy(stats):
    """Apply the three-gate threshold to determine label recovery policy.

    Thresholds account for inherent step_5 extrapolation error:
    traj_transform_to_global maps 6 points → 5 points, so the 6th point
    can only be linearly extrapolated, introducing ~0.5m error.
    Steps 0-4 are exactly recoverable (roundtrip through same ego_box).

      disk_recover:  global_p95 < 0.50 AND step4_p95 < 0.10 AND global_p99 < 1.00
      down_weight:   global_p95 < 1.00 AND step4_p95 < 0.20 AND global_p99 < 2.00
      else:          teacher_rerun_only
    """
    global_p95 = stats.get('global_p95', float('inf'))
    global_p99 = stats.get('global_p99', float('inf'))

    step4_key = 'step_4'  # last exactly-recoverable step (0-indexed)
    step4_p95 = float('inf')
    if 'per_step' in stats and step4_key in stats['per_step']:
        step4_p95 = stats['per_step'][step4_key]['p95']
    elif 'per_step' in stats:
        last_key = max(stats['per_step'].keys())
        step4_p95 = stats['per_step'][last_key]['p95']

    if (global_p95 < 0.50 and step4_p95 < 0.10 and global_p99 < 1.00):
        mode = 'disk_recover'
    elif (global_p95 < 1.00 and step4_p95 < 0.20 and global_p99 < 2.00):
        mode = 'down_weight'
    else:
        mode = 'teacher_rerun_only'

    return {
        'mode': mode,
        'p95_error': global_p95,
        'step4_p95_error': step4_p95,
        'p99_error': global_p99,
        'timestamp': datetime.now().isoformat(),
    }


def generate_boxplot(per_step_errors, output_path):
    """Generate per-step L2 error boxplot (steps 1, 3, 5)."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib not available, skipping boxplot generation")
        return

    steps_to_plot = [0, 2, 4]
    labels = ['Step 1', 'Step 3', 'Step 5']
    data = []

    for step_idx in steps_to_plot:
        if step_idx in per_step_errors:
            data.append(per_step_errors[step_idx])
        else:
            data.append([])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot(data, labels=labels, showfliers=True,
               flierprops=dict(markersize=2, alpha=0.3))
    ax.set_ylabel('L2 Error (m)')
    ax.set_title('Label Recovery: Per-Step L2 Error Distribution\n'
                 '(raw ego 6×2 vs inverse-transformed disk 5×3→6×2)')
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"  Boxplot saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Phase 0-Pre: label recovery L2 analysis')
    parser.add_argument('--dump_dir', type=str,
                        default='audit/raw_plan_dump')
    parser.add_argument('--simulation_root', type=str,
                        default='links/outputs/simulation')
    parser.add_argument('--output_dir', type=str, default='audit')
    args = parser.parse_args()

    dump_dir = os.path.join(POSTTRAIN_ROOT, args.dump_dir)
    sim_root = os.path.join(POSTTRAIN_ROOT, args.simulation_root)
    output_dir = os.path.join(POSTTRAIN_ROOT, args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    manifest_path = os.path.join(dump_dir, 'dump_manifest.json')
    if not os.path.exists(manifest_path):
        print(f"ERROR: dump_manifest.json not found at {manifest_path}")
        print("Run runtime_dump.py first.")
        sys.exit(1)

    with open(manifest_path) as f:
        manifest = json.load(f)

    print(f"Analyzing {manifest['total_episodes']} episodes "
          f"from {manifest['n_scenes']} scenes...")

    all_l2 = []
    per_step_errors = defaultdict(list)
    per_scene_errors = defaultdict(list)
    per_adv_errors = defaultdict(list)
    n_total_frames = 0

    for ep in manifest['episodes']:
        ad_model = ep['ad_model']
        scene_id = ep['scene_id']
        adv_level = ep['adv_level']
        source_dir = ep['source_dir']

        ep_dump_dir = os.path.join(dump_dir, ad_model, scene_id, adv_level)
        raw_pkl_dir = os.path.join(ep_dump_dir, '_raw_plan_dump')
        if not os.path.isdir(raw_pkl_dir):
            continue

        result = analyze_episode(raw_pkl_dir, ep_dump_dir)
        all_l2.extend(result['all_l2'])
        n_total_frames += result['n_frames_compared']

        for k, v in result['per_step_errors'].items():
            per_step_errors[k].extend(v)
        per_scene_errors[scene_id].extend(result['all_l2'])
        per_adv_errors[adv_level].extend(result['all_l2'])

    if not all_l2:
        print("WARNING: No data to analyze. Ensure runtime_dump.py has been run.")
        policy = {
            'mode': 'teacher_rerun_only',
            'p95_error': float('inf'),
            'step5_p95_error': float('inf'),
            'p99_error': float('inf'),
            'timestamp': datetime.now().isoformat(),
            'note': 'No dump data available; defaulting to teacher_rerun_only',
        }
        with open(os.path.join(output_dir, 'label_recovery_policy.json'), 'w') as f:
            json.dump(policy, f, indent=2)
        print(f"  Policy written (default): {policy['mode']}")
        return

    stats = compute_statistics(all_l2, per_step_errors)

    per_scene_stats = {}
    for scene_id, errs in per_scene_errors.items():
        arr = np.array(errs)
        per_scene_stats[scene_id] = {
            'mean': float(np.mean(arr)),
            'p95': float(np.percentile(arr, 95)),
            'n': len(arr),
        }

    per_adv_stats = {}
    for adv_level, errs in per_adv_errors.items():
        arr = np.array(errs)
        per_adv_stats[adv_level] = {
            'mean': float(np.mean(arr)),
            'p95': float(np.percentile(arr, 95)),
            'n': len(arr),
        }

    report = {
        'summary': stats,
        'per_scene': per_scene_stats,
        'per_adv_level': per_adv_stats,
        'n_episodes': manifest['total_episodes'],
        'n_frames_compared': n_total_frames,
        'timestamp': datetime.now().isoformat(),
    }

    report_path = os.path.join(output_dir, 'raw_plan_dump_report.json')
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"\nReport written to {report_path}")

    policy = determine_policy(stats)
    policy_path = os.path.join(output_dir, 'label_recovery_policy.json')
    with open(policy_path, 'w') as f:
        json.dump(policy, f, indent=2)
    print(f"Policy written to {policy_path}")

    print(f"\n=== Label Recovery Analysis Results ===")
    print(f"  Total frames compared: {n_total_frames}")
    print(f"  Global p50: {stats['global_p50']:.4f} m")
    print(f"  Global p95: {stats['global_p95']:.4f} m")
    print(f"  Global p99: {stats['global_p99']:.4f} m")
    for step_key in sorted(stats.get('per_step', {}).keys()):
        s = stats['per_step'][step_key]
        print(f"  {step_key} p95: {s['p95']:.4f} m")
    print(f"\n  >>> Decision: {policy['mode']} <<<")

    boxplot_path = os.path.join(output_dir, 'label_recovery_per_step.png')
    generate_boxplot(per_step_errors, boxplot_path)


if __name__ == '__main__':
    main()
