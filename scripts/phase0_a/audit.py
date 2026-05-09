#!/usr/bin/env python3
"""Phase 0-A: Full data audit across all ~7030 episodes.

Implements the 9-point checklist from the frozen plan:
  1. File completeness
  2. Frame count consistency
  3. planned_traj shape
  4. Coordinate reversibility (references label_recovery_policy.json)
  5. eval.details completeness
  6. cam_params validity
  7. Frame rate consistency
  8. adv_level vocabulary generation → adv_level_vocab.json
  9. adv_level × risk_bucket cross table

Usage:
    python scripts/phase0_a/audit.py \
        --simulation_root links/outputs/simulation \
        --ad_models uniad,vad,ltf \
        --output_dir audit
"""

import argparse
import csv
import json
import math
import os
import pickle
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from tqdm import tqdm

POSTTRAIN_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(POSTTRAIN_ROOT, 'links'))
sys.path.insert(0, POSTTRAIN_ROOT)

REQUIRED_FILES = ['data.pkl', 'infos.pkl', 'eval.json']
OPTIONAL_FILES = ['video.mp4', 'scene.ply', 'ground.ply',
                  'meta.yaml', 'version_info.json']
EXPECTED_CAMS = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT',
                 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']

ADV_LEVEL_MIN_COUNT = 10
KNOWN_ADV_LEVELS_REGEX = re.compile(
    r'_(idm|attack|standard|mild|aggressive|extreme|agg|none)(?:_run\d+)?$')

CANONICAL_SHAPES = {
    'uniad': {(5, 3)},
    'vad':   {(5, 3)},
    'ltf':   {(7, 3)},
}

TOLERATED_SHAPES = {(5, 3), (6, 2), (6, 3), (7, 3)}

SKIP_PREFIXES = ['iteropt_', 'adversarial_config_', 'log_replay']


def extract_scene_id(dirname):
    m = re.match(r'(scene-\d+)', dirname)
    return m.group(1) if m else None


def extract_adv_level(dirname):
    """Extract adv_level from episode directory name.

    Pattern: scene-XXXX_..._{adv_level}[_runN]
    Falls back to 'unknown' if no match.
    """
    m = KNOWN_ADV_LEVELS_REGEX.search(dirname)
    if m:
        return m.group(1)
    parts = dirname.split('_')
    for p in reversed(parts):
        if re.match(r'^run\d+$', p):
            continue
        if p in ('uniad', 'vad', 'ltf', 'logreplay'):
            return p
        return p
    return 'unknown'


def should_skip_episode(dirname):
    for prefix in SKIP_PREFIXES:
        if dirname.startswith(prefix):
            return True
    if '_logreplay_' in dirname or dirname.endswith('_logreplay'):
        return True
    return False


def compute_risk_bucket(infos_frame, obj_boxes):
    """Compute 4-bucket risk label (frozen v1: NPC density × TTC)."""
    ego_pos = np.array(infos_frame.get('ego_pos', [0, 0, 0]))[:2]

    npc_count = 0
    if obj_boxes is not None:
        for obj in obj_boxes:
            obj_pos = np.array(obj[:2])
            if np.linalg.norm(obj_pos - ego_pos) < 5.0:
                npc_count += 1

    npc_density = '0-1' if npc_count <= 1 else '2+'

    ego_velo = abs(infos_frame.get('ego_velo', 0))
    min_dist = float('inf')
    if obj_boxes is not None:
        for obj in obj_boxes:
            d = np.linalg.norm(np.array(obj[:2]) - ego_pos)
            if d < min_dist:
                min_dist = d
    if ego_velo > 0.1 and min_dist < 100:
        ttc = min_dist / ego_velo
    else:
        ttc = float('inf')

    ttc_bucket = '<1.5s' if ttc < 1.5 else '>=1.5s'
    return f'{npc_density}_{ttc_bucket}'


def check_file_completeness(ep_dir):
    """Check 1: file completeness."""
    issues = []
    for f in REQUIRED_FILES:
        fpath = os.path.join(ep_dir, f)
        if not os.path.exists(fpath):
            issues.append(f'missing_{f}')
        elif os.path.getsize(fpath) == 0:
            issues.append(f'empty_{f}')
    return issues


def load_episode(ep_dir):
    """Load data.pkl, infos.pkl, eval.json. Returns (frames, infos, eval_data) or raises."""
    with open(os.path.join(ep_dir, 'data.pkl'), 'rb') as f:
        data = pickle.load(f)
    frames = data[0]['frames'] if isinstance(data, list) else data['frames']

    with open(os.path.join(ep_dir, 'infos.pkl'), 'rb') as f:
        infos = pickle.load(f)

    with open(os.path.join(ep_dir, 'eval.json')) as f:
        eval_data = json.load(f)

    return frames, infos, eval_data


def check_frame_consistency(frames, infos, eval_data):
    """Check 2: frame count consistency."""
    n_data = len(frames)
    n_infos = len(infos)
    details = eval_data.get('details', {})
    n_details = len(details)
    ep_meta = eval_data.get('episode_meta', {})
    n_meta = ep_meta.get('total_sim_steps', -1)

    counts = {'data_frames': n_data, 'infos': n_infos,
              'details': n_details, 'meta_steps': n_meta}

    if not (n_data == n_infos == n_details == n_meta):
        return counts, False
    return counts, True


def check_traj_shape(frames, ad_model):
    """Check 3: planned_traj shape — canonical / tolerated / invalid per ad_model."""
    canonical = CANONICAL_SHAPES.get(ad_model, set())
    shapes = Counter()
    invalid_frames = []
    tolerated_frames = []

    for i, frame in enumerate(frames):
        traj = frame.get('planned_traj', {}).get('traj')
        if traj is None:
            shapes['None'] += 1
            invalid_frames.append(i)
            continue
        arr = np.array(traj)
        s = tuple(arr.shape)
        shapes[str(s)] += 1
        if s in canonical:
            pass
        elif s in TOLERATED_SHAPES:
            tolerated_frames.append(i)
        else:
            invalid_frames.append(i)

    non_none = {k: v for k, v in shapes.items() if k != 'None'}
    dominant_shape = max(non_none, key=non_none.get) if non_none else 'None'

    if invalid_frames:
        status = 'invalid'
    elif tolerated_frames:
        status = 'tolerated'
    else:
        status = 'canonical'

    return dict(shapes), invalid_frames, tolerated_frames, dominant_shape, status


def check_eval_completeness(eval_data):
    """Check 5: eval.details completeness for nc/dac/ttc/c/pdms."""
    details = eval_data.get('details', {})
    if not details:
        return 0.0, 0

    total = len(details)
    complete = 0
    metrics = ['nc', 'dac', 'ttc', 'c', 'pdms']

    for _k, v in details.items():
        if isinstance(v, dict) and all(m in v and v[m] is not None for m in metrics):
            complete += 1

    ratio = complete / total if total > 0 else 0.0
    return ratio, total


def check_cam_params(infos):
    """Check 6: cam_params validity (6 cameras, non-singular matrices)."""
    issues = []
    if not infos:
        return ['no_infos']

    for cam_name in EXPECTED_CAMS:
        cam = infos[0].get('cam_params', {}).get(cam_name)
        if cam is None:
            issues.append(f'missing_cam_{cam_name}')
            continue
        for mat_key in ['v2c', 'l2c']:
            mat = cam.get(mat_key)
            if mat is None:
                issues.append(f'{cam_name}_{mat_key}_missing')
                continue
            mat_arr = np.array(mat)
            if mat_arr.shape not in ((4, 4), (3, 3)):
                issues.append(f'{cam_name}_{mat_key}_shape_{mat_arr.shape}')
            elif abs(np.linalg.det(mat_arr[:3, :3])) < 1e-10:
                issues.append(f'{cam_name}_{mat_key}_singular')
    return issues


def check_frame_rate(frames):
    """Check 7: dt consistency (~0.25s, jitter < 5%)."""
    if len(frames) < 2:
        return 0.25, 0.0, True

    timestamps = [f['time_stamp'] for f in frames]
    dts = [timestamps[i+1] - timestamps[i] for i in range(len(timestamps)-1)]
    if not dts:
        return 0.25, 0.0, True

    mean_dt = np.mean(dts)
    jitter = np.std(dts) / mean_dt if mean_dt > 0 else 0
    ok = abs(mean_dt - 0.25) < 0.05 and jitter < 0.05
    return float(mean_dt), float(jitter), ok


def audit_single_episode(ep_dir, ep_name, ad_model):
    """Run all 9 checks on a single episode. Returns audit record dict."""
    scene_id = extract_scene_id(ep_name)
    adv_level = extract_adv_level(ep_name)

    record = {
        'scenario': ep_name,
        'ad_model': ad_model,
        'scene_id': scene_id or 'unknown',
        'adv_level': adv_level,
        'pass_audit': True,
        'issues': [],
    }

    _early_defaults = {
        'n_frames': 0, 'termination_reason': 'unknown',
        'pdms': None, 'rc': None, 'has_collision': None,
        'traj_shape': 'None', 'traj_shape_status': 'invalid',
    }

    file_issues = check_file_completeness(ep_dir)
    if file_issues:
        record['issues'].extend(file_issues)
        record['pass_audit'] = False
        record.update(_early_defaults)
        return record

    try:
        frames, infos, eval_data = load_episode(ep_dir)
    except Exception as e:
        record['issues'].append(f'load_error: {str(e)[:100]}')
        record['pass_audit'] = False
        record.update(_early_defaults)
        return record

    frame_counts, frames_ok = check_frame_consistency(frames, infos, eval_data)
    record['n_frames'] = frame_counts['data_frames']
    if not frames_ok:
        record['issues'].append(f'frame_mismatch:{json.dumps(frame_counts)}')
        record['pass_audit'] = False

    traj_shapes, invalid_frames, tolerated_frames, dominant_shape, traj_status = \
        check_traj_shape(frames, ad_model)
    record['traj_shapes'] = traj_shapes
    record['traj_shape'] = dominant_shape
    record['traj_shape_status'] = traj_status
    if traj_status == 'invalid':
        record['issues'].append(
            f'invalid_traj_shape_frames:{len(invalid_frames)}')
        record['pass_audit'] = False
    elif traj_status == 'tolerated':
        record['issues'].append(
            f'tolerated_traj_shape_frames:{len(tolerated_frames)}')

    eval_ratio, eval_total = check_eval_completeness(eval_data)
    record['eval_completeness'] = eval_ratio
    if eval_ratio < 0.99:
        record['issues'].append(f'eval_incomplete:{eval_ratio:.3f}')

    cam_issues = check_cam_params(infos)
    if cam_issues:
        record['issues'].extend(cam_issues)
        record['pass_audit'] = False

    mean_dt, jitter, dt_ok = check_frame_rate(frames)
    record['mean_dt'] = mean_dt
    record['dt_jitter'] = jitter
    if not dt_ok:
        record['issues'].append(f'dt_anomaly:mean={mean_dt:.4f},jitter={jitter:.4f}')

    ep_meta = eval_data.get('episode_meta', {})
    record['termination_reason'] = ep_meta.get('termination_reason', 'unknown')
    record['pdms'] = eval_data.get('pdms')
    record['rc'] = eval_data.get('rc')
    record['hdscore'] = eval_data.get('hdscore')
    record['has_collision'] = record['termination_reason'] == 'collision'

    if frames and infos:
        mid = len(frames) // 2
        obj_boxes = frames[mid].get('obj_boxes', [])
        info_mid = infos[mid] if mid < len(infos) else infos[0]
        record['risk_bucket_sample'] = compute_risk_bucket(info_mid, obj_boxes)

    return record


def generate_adv_level_vocab(adv_counter):
    """Generate adv_level_vocab.json from frequency counts."""
    whitelist = sorted(
        [k for k, v in adv_counter.items() if v >= ADV_LEVEL_MIN_COUNT])
    blacklist = sorted(
        [k for k, v in adv_counter.items() if v < ADV_LEVEL_MIN_COUNT])
    return {
        'whitelist': whitelist,
        'blacklist': blacklist,
        'counts': dict(adv_counter.most_common()),
        'min_count_threshold': ADV_LEVEL_MIN_COUNT,
        'timestamp': datetime.now().isoformat(),
    }


def generate_cross_table(records, whitelist):
    """Check 9: adv_level × risk_bucket cross table."""
    table = defaultdict(lambda: {'count': 0, 'collision_count': 0})

    for r in records:
        if r['adv_level'] not in whitelist:
            continue
        rb = r.get('risk_bucket_sample', 'unknown')
        key = f"{r['adv_level']}_{rb}"
        table[key]['count'] += 1
        if r.get('has_collision'):
            table[key]['collision_count'] += 1

    result = {}
    for key, val in sorted(table.items()):
        col_rate = val['collision_count'] / val['count'] if val['count'] > 0 else 0
        result[key] = {
            'count': val['count'],
            'collision_count': val['collision_count'],
            'collision_rate': round(col_rate, 4),
            'sparse': val['count'] < 20,
        }
    return result


def main():
    parser = argparse.ArgumentParser(
        description='Phase 0-A: full data audit (~7030 episodes)')
    parser.add_argument('--simulation_root', type=str,
                        default='links/outputs/simulation')
    parser.add_argument('--ad_models', type=str, default='uniad,vad,ltf')
    parser.add_argument('--output_dir', type=str, default='audit')
    args = parser.parse_args()

    sim_root = os.path.join(POSTTRAIN_ROOT, args.simulation_root)
    output_dir = os.path.join(POSTTRAIN_ROOT, args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    ad_models = args.ad_models.split(',')

    episode_dirs = []
    for ad_model in ad_models:
        ad_dir = os.path.join(sim_root, ad_model)
        if not os.path.isdir(ad_dir):
            print(f"WARNING: {ad_dir} not found, skipping {ad_model}")
            continue
        for entry in sorted(os.listdir(ad_dir)):
            if should_skip_episode(entry):
                continue
            ep_path = os.path.join(ad_dir, entry)
            if os.path.isdir(ep_path):
                episode_dirs.append((ad_model, entry, ep_path))

    print(f"Found {len(episode_dirs)} episodes across {', '.join(ad_models)}")
    print(f"Output directory: {output_dir}")

    records = []
    failed = []
    adv_counter = Counter()
    traj_shape_global = Counter()
    frame_alignment_stats = {'consistent': 0, 'inconsistent': 0, 'mismatches': []}

    for ad_model, ep_name, ep_dir in tqdm(episode_dirs, desc='Auditing'):
        record = audit_single_episode(ep_dir, ep_name, ad_model)
        records.append(record)
        adv_counter[record['adv_level']] += 1

        if record.get('traj_shapes'):
            for s, c in record['traj_shapes'].items():
                traj_shape_global[s] += c

        if not record['pass_audit']:
            failed.append({
                'scenario': ep_name,
                'ad_model': ad_model,
                'issues': record['issues'],
            })

        if 'frame_mismatch' in str(record.get('issues', [])):
            frame_alignment_stats['inconsistent'] += 1
            frame_alignment_stats['mismatches'].append(ep_name)
        else:
            frame_alignment_stats['consistent'] += 1

    # --- Output 1: meta_index.csv ---
    csv_path = os.path.join(output_dir, 'meta_index.csv')
    csv_fields = ['scene_id', 'ad_model', 'adv_level', 'scenario',
                  'n_frames', 'traj_shape', 'traj_shape_status',
                  'termination_reason', 'pdms', 'rc',
                  'hdscore', 'has_collision', 'pass_audit',
                  'risk_bucket_sample', 'eval_completeness']
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields, extrasaction='ignore')
        writer.writeheader()
        for r in records:
            writer.writerow(r)
    print(f"\nmeta_index.csv: {len(records)} rows -> {csv_path}")

    # --- Output 2: audit_failed.json ---
    failed_path = os.path.join(output_dir, 'audit_failed.json')
    with open(failed_path, 'w') as f:
        json.dump(failed, f, indent=2)
    print(f"audit_failed.json: {len(failed)} failures -> {failed_path}")

    # --- Output 3: adv_level_vocab.json ---
    vocab = generate_adv_level_vocab(adv_counter)
    vocab_path = os.path.join(output_dir, 'adv_level_vocab.json')
    with open(vocab_path, 'w') as f:
        json.dump(vocab, f, indent=2)
    print(f"adv_level_vocab.json: whitelist={vocab['whitelist']} -> {vocab_path}")

    # --- Output 4: frame_alignment_report.json ---
    frame_report = {
        'consistent': frame_alignment_stats['consistent'],
        'inconsistent': frame_alignment_stats['inconsistent'],
        'mismatched_episodes': frame_alignment_stats['mismatches'][:50],
        'timestamp': datetime.now().isoformat(),
    }
    frame_path = os.path.join(output_dir, 'frame_alignment_report.json')
    with open(frame_path, 'w') as f:
        json.dump(frame_report, f, indent=2)

    # --- Output 5: risk_bucket_cross_table.json ---
    cross_table = generate_cross_table(records, vocab['whitelist'])
    cross_path = os.path.join(output_dir, 'risk_bucket_cross_table.json')
    with open(cross_path, 'w') as f:
        json.dump(cross_table, f, indent=2)

    # --- Output 6: planned_traj_shape_histogram.png ---
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        shapes = list(traj_shape_global.keys())
        counts = [traj_shape_global[s] for s in shapes]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(shapes, counts, color='steelblue')
        ax.set_xlabel('Frame Count')
        ax.set_title('planned_traj Shape Distribution (all episodes)')
        for i, c in enumerate(counts):
            ax.text(c + max(counts) * 0.01, i, str(c), va='center')
        fig.tight_layout()
        hist_path = os.path.join(output_dir, 'planned_traj_shape_histogram.png')
        fig.savefig(hist_path, dpi=150)
        plt.close(fig)
        print(f"Shape histogram -> {hist_path}")
    except ImportError:
        print("  matplotlib not available, skipping histogram")

    # --- Check 4: label_recovery_policy reference ---
    policy_path = os.path.join(output_dir, 'label_recovery_policy.json')
    if os.path.exists(policy_path):
        with open(policy_path) as f:
            policy = json.load(f)
        print(f"\nlabel_recovery_policy.json: mode={policy.get('mode')}")
    else:
        print(f"\nWARNING: {policy_path} not found. "
              "Run phase0_pre/analyze_label_recovery.py first.")

    # --- Summary ---
    n_pass = sum(1 for r in records if r['pass_audit'])
    n_fail = len(failed)
    print(f"\n{'='*60}")
    print(f"Phase 0-A Audit Summary")
    print(f"{'='*60}")
    print(f"  Total episodes scanned:  {len(records)}")
    print(f"  Passed audit:            {n_pass}")
    print(f"  Failed audit:            {n_fail}")
    print(f"  Frame consistency:       "
          f"{frame_alignment_stats['consistent']}/{len(records)}")
    print(f"  adv_level whitelist:     {vocab['whitelist']}")
    print(f"  adv_level counts:")
    for k, v in adv_counter.most_common():
        tag = '✓' if k in vocab['whitelist'] else '✗'
        print(f"    {tag} {k:20s} = {v}")
    print(f"  Traj shape distribution: {dict(traj_shape_global)}")
    traj_status_counter = Counter(r.get('traj_shape_status', '?') for r in records)
    print(f"  Traj shape status:       {dict(traj_status_counter)}")

    if n_fail == 0:
        print(f"\n  >>> GO: audit_failed.json is EMPTY — ready for Phase 0-B <<<")
    else:
        print(f"\n  >>> BLOCKED: {n_fail} episodes failed audit. "
              f"Fix or mark as ignorable before proceeding. <<<")


if __name__ == '__main__':
    main()
