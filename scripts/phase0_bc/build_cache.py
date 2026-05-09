#!/usr/bin/env python3
"""Phase 0-B: Build structured cache from audited simulation episodes.

Reads audit/meta_index.csv to process only audit-passing episodes.
Generates cache/frames/{ad}/{scenario}.pt + meta_index.parquet + teacher_flag_vocab.json.

Usage:
    python scripts/phase0_bc/build_cache.py \
        --simulation_root links/outputs/simulation \
        --audit_dir audit \
        --output_dir cache \
        --label_policy audit/label_recovery_policy.json
"""

import argparse
import csv
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

POSTTRAIN_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(POSTTRAIN_ROOT, 'links'))
sys.path.insert(0, POSTTRAIN_ROOT)

from posttrain.data.cache_builder import (
    build_episode_cache,
    write_teacher_flag_vocab,
)


def load_meta_index(audit_dir):
    """Load meta_index.csv and filter to audit-passing episodes."""
    csv_path = os.path.join(audit_dir, 'meta_index.csv')
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"meta_index.csv not found at {csv_path}. Run audit.py first.")

    episodes = []
    with open(csv_path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            episodes.append(row)
    return episodes


def load_label_policy(policy_path):
    if not os.path.exists(policy_path):
        print(f"WARNING: {policy_path} not found. "
              "Defaulting to teacher_rerun_only.")
        return {'mode': 'teacher_rerun_only'}
    with open(policy_path) as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(
        description='Phase 0-B: build structured cache')
    parser.add_argument('--simulation_root', type=str,
                        default='links/outputs/simulation')
    parser.add_argument('--audit_dir', type=str, default='audit')
    parser.add_argument('--output_dir', type=str, default='cache')
    parser.add_argument('--label_policy', type=str,
                        default='audit/label_recovery_policy.json')
    parser.add_argument('--skip_failed', action='store_true', default=True,
                        help='Skip episodes that failed audit')
    args = parser.parse_args()

    sim_root = os.path.join(POSTTRAIN_ROOT, args.simulation_root)
    audit_dir = os.path.join(POSTTRAIN_ROOT, args.audit_dir)
    output_dir = os.path.join(POSTTRAIN_ROOT, args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'frames'), exist_ok=True)

    label_policy = load_label_policy(
        os.path.join(POSTTRAIN_ROOT, args.label_policy))
    print(f"Label recovery policy: mode={label_policy.get('mode')}")

    episodes = load_meta_index(audit_dir)
    print(f"Loaded {len(episodes)} episodes from meta_index.csv")

    if args.skip_failed:
        episodes = [e for e in episodes if e.get('pass_audit', 'True') == 'True']
        print(f"After filtering audit failures: {len(episodes)} episodes")

    vocab = None
    vocab_path = os.path.join(audit_dir, 'adv_level_vocab.json')
    if os.path.exists(vocab_path):
        with open(vocab_path) as f:
            vocab = json.load(f)
        whitelist = set(vocab.get('whitelist', []))
        episodes = [e for e in episodes if e.get('adv_level') in whitelist]
        print(f"After adv_level whitelist filter: {len(episodes)} episodes")

    write_teacher_flag_vocab(output_dir)
    print(f"teacher_flag_vocab.json written to {output_dir}")

    meta_rows = []
    success = 0
    errors = 0

    for ep in tqdm(episodes, desc='Building cache'):
        ad_model = ep['ad_model']
        scenario = ep['scenario']
        ep_dir = os.path.join(sim_root, ad_model, scenario)

        if not os.path.isdir(ep_dir):
            errors += 1
            continue

        try:
            with open(os.path.join(ep_dir, 'data.pkl'), 'rb') as f:
                data = pickle.load(f)
            frames = data[0]['frames'] if isinstance(data, list) else data['frames']

            with open(os.path.join(ep_dir, 'infos.pkl'), 'rb') as f:
                infos = pickle.load(f)

            with open(os.path.join(ep_dir, 'eval.json')) as f:
                eval_data = json.load(f)

            cache_entry = build_episode_cache(
                frames, infos, eval_data, ep_dir,
                label_policy, sim_root)

            ad_cache_dir = os.path.join(output_dir, 'frames', ad_model)
            os.makedirs(ad_cache_dir, exist_ok=True)
            cache_path = os.path.join(ad_cache_dir, f'{scenario}.pt')
            torch.save(cache_entry, cache_path)

            meta_rows.append({
                'scene_id': ep.get('scene_id', ''),
                'ad_model': ad_model,
                'adv_level': ep.get('adv_level', ''),
                'scenario': scenario,
                'n_frames': len(frames),
                'termination_reason': eval_data.get(
                    'episode_meta', {}).get('termination_reason', ''),
                'pdms': eval_data.get('pdms'),
                'rc': eval_data.get('rc'),
                'hdscore': eval_data.get('hdscore'),
                'has_collision': eval_data.get(
                    'episode_meta', {}).get(
                    'termination_reason') == 'collision',
                'cache_path': os.path.relpath(cache_path, output_dir),
            })
            success += 1

        except Exception as e:
            print(f"\n  ERROR caching {ad_model}/{scenario}: {e}")
            errors += 1
            continue

    try:
        import pandas as pd
        df = pd.DataFrame(meta_rows)
        parquet_path = os.path.join(output_dir, 'meta_index.parquet')
        df.to_parquet(parquet_path, index=False)
        print(f"\nmeta_index.parquet: {len(df)} rows -> {parquet_path}")
    except ImportError:
        csv_fallback = os.path.join(output_dir, 'meta_index.csv')
        with open(csv_fallback, 'w', newline='') as f:
            if meta_rows:
                writer = csv.DictWriter(f, fieldnames=meta_rows[0].keys())
                writer.writeheader()
                writer.writerows(meta_rows)
        print(f"\nmeta_index.csv (parquet unavailable): {len(meta_rows)} rows")

    print(f"\n{'='*60}")
    print(f"Phase 0-B Cache Build Summary")
    print(f"{'='*60}")
    print(f"  Episodes processed: {success}")
    print(f"  Errors:             {errors}")
    print(f"  Label policy mode:  {label_policy.get('mode')}")
    print(f"  Output:             {output_dir}")

    pt_count = sum(
        1 for root, dirs, files in os.walk(os.path.join(output_dir, 'frames'))
        for f in files if f.endswith('.pt'))
    print(f"  .pt files created:  {pt_count}")


if __name__ == '__main__':
    main()
