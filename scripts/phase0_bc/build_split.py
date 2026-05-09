#!/usr/bin/env python3
"""Phase 0-C: Build scene-based train/val/test split.

Reads cache/meta_index.parquet (or audit/meta_index.csv as fallback),
generates cache/split_manifest.json, and verifies the split invariant.

Usage:
    python scripts/phase0_bc/build_split.py \
        --cache_dir cache \
        --audit_dir audit \
        --seed 42
"""

import argparse
import csv
import json
import os
import sys

POSTTRAIN_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, POSTTRAIN_ROOT)

from posttrain.data.split_manager import (
    build_scene_split,
    verify_split_invariant,
    compute_split_statistics,
)


def load_meta_rows(cache_dir, audit_dir):
    """Load episode metadata, preferring parquet from cache."""
    parquet_path = os.path.join(cache_dir, 'meta_index.parquet')
    csv_cache = os.path.join(cache_dir, 'meta_index.csv')
    csv_audit = os.path.join(audit_dir, 'meta_index.csv')

    try:
        import pandas as pd
        if os.path.exists(parquet_path):
            df = pd.read_parquet(parquet_path)
            return df.to_dict('records')
        elif os.path.exists(csv_cache):
            df = pd.read_csv(csv_cache)
            return df.to_dict('records')
    except ImportError:
        pass

    for path in [csv_cache, csv_audit]:
        if os.path.exists(path):
            with open(path, newline='') as f:
                return list(csv.DictReader(f))

    raise FileNotFoundError(
        "No meta_index found. Run build_cache.py or audit.py first.")


def main():
    parser = argparse.ArgumentParser(
        description='Phase 0-C: scene-based split')
    parser.add_argument('--cache_dir', type=str, default='cache')
    parser.add_argument('--audit_dir', type=str, default='audit')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--train_ratio', type=float, default=0.6)
    parser.add_argument('--val_ratio', type=float, default=0.2)
    args = parser.parse_args()

    cache_dir = os.path.join(POSTTRAIN_ROOT, args.cache_dir)
    audit_dir = os.path.join(POSTTRAIN_ROOT, args.audit_dir)
    os.makedirs(cache_dir, exist_ok=True)

    meta_rows = load_meta_rows(cache_dir, audit_dir)
    print(f"Loaded {len(meta_rows)} episode records")

    all_scenes = sorted({r.get('scene_id', '') for r in meta_rows} - {''})
    print(f"Unique scenes: {len(all_scenes)}")

    manifest = build_scene_split(
        all_scenes, seed=args.seed,
        train_ratio=args.train_ratio, val_ratio=args.val_ratio)

    print(f"\nSplit result:")
    print(f"  train: {manifest['n_train']} scenes")
    print(f"  val:   {manifest['n_val']} scenes")
    print(f"  test:  {manifest['n_test']} scenes")

    ok, violations = verify_split_invariant(meta_rows, manifest['split_map'])
    if ok:
        print(f"\n  Invariant check PASSED: no scene spans multiple splits")
    else:
        print(f"\n  Invariant check FAILED:")
        for v in violations[:20]:
            print(f"    {v}")
        print("  This is a critical error — aborting.")
        sys.exit(1)

    vocab_path = os.path.join(audit_dir, 'adv_level_vocab.json')
    whitelist = []
    if os.path.exists(vocab_path):
        with open(vocab_path) as f:
            whitelist = json.load(f).get('whitelist', [])

    stats = compute_split_statistics(meta_rows, manifest['split_map'], whitelist)
    manifest['statistics'] = {k: dict(v) for k, v in stats.items()}

    manifest_path = os.path.join(cache_dir, 'split_manifest.json')
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)
    print(f"\nsplit_manifest.json written to {manifest_path}")

    try:
        import pandas as pd
        parquet_path = os.path.join(cache_dir, 'meta_index.parquet')
        if os.path.exists(parquet_path):
            df = pd.read_parquet(parquet_path)
            df['split'] = df['scene_id'].map(manifest['split_map'])
            df.to_parquet(parquet_path, index=False)
            print(f"meta_index.parquet updated with split column")
    except ImportError:
        pass

    print(f"\nPer-split episode counts:")
    for split_name in ['train', 'val', 'test']:
        s = stats.get(split_name, {})
        total = s.get('total', 0)
        print(f"  {split_name}: {total} episodes")
        for k, v in sorted(s.items()):
            if k != 'total':
                print(f"    {k}: {v}")


if __name__ == '__main__':
    main()
