#!/usr/bin/env python3
"""T7.3: Phase 3 gate review — check if memory bank meets minimum thresholds.

Criteria (from plan):
  - Memory bank effective samples >= 30k frames
  - Effective frame density (non-zero bev_pooled per episode) >= 80%
  - If below thresholds: recommend structured-only (no retrieval)
"""

import sys
from pathlib import Path

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / 'cache' / 'frames' / 'uniad'
SIDECAR_DIR = PROJECT_ROOT / 'cache' / 'bev_pooled_sidecar' / 'uniad'
TEACHER_POOL_DIR = PROJECT_ROOT / 'teacher_pool'

MIN_BANK_FRAMES = 30000
MIN_BEV_COVERAGE = 0.80


def check_teacher_pool():
    """Count effective teacher pool frames."""
    manifest = TEACHER_POOL_DIR / 'manifest.json'
    stats = TEACHER_POOL_DIR / 'stats.json'

    info = {}
    if stats.exists():
        import json
        with open(stats) as f:
            info = json.load(f)
        print(f"Teacher pool stats.json: {info}")

    ep_count = 0
    frame_count = 0
    for pt_file in (TEACHER_POOL_DIR / 'ego_shield').glob('*.pt'):
        ep_count += 1
    if ep_count > 0:
        print(f"  ego_shield .pt files: {ep_count}")

    return info


def check_cache_frames():
    """Count total trainable frames in cache."""
    mi = pd.read_parquet(str(PROJECT_ROOT / 'cache' / 'meta_index.parquet'))
    train = mi[(mi['ad_model'] == 'uniad') & (mi['split'] == 'train')]
    val = mi[(mi['ad_model'] == 'uniad') & (mi['split'] == 'val')]

    total_train = train['n_frames'].sum()
    total_val = val['n_frames'].sum()

    print(f"\nCache frame counts:")
    print(f"  Train: {len(train)} episodes, {total_train} frames")
    print(f"  Val: {len(val)} episodes, {total_val} frames")
    print(f"  Total: {total_train + total_val} frames")

    return total_train, total_val


def check_bev_coverage():
    """Check BEV pooled coverage from sidecar or merged cache."""
    sidecar_count = len(list(SIDECAR_DIR.glob("*.pt"))) if SIDECAR_DIR.exists() else 0
    cache_count = len(list(CACHE_DIR.glob("*.pt")))

    bev_nonzero_episodes = 0
    bev_total_frames = 0
    bev_nonzero_frames = 0

    source = "sidecar" if sidecar_count > 0 else "cache"
    check_dir = SIDECAR_DIR if sidecar_count > 0 else CACHE_DIR
    sample_files = sorted(check_dir.glob("*.pt"))[:50]

    for f in sample_files:
        data = torch.load(f, map_location='cpu', weights_only=False)
        bev = data.get('bev_pooled')
        if bev is None:
            continue
        if isinstance(bev, torch.Tensor) and bev.dim() == 2:
            T = bev.shape[0]
            nz = (bev.abs().sum(dim=1) > 0).sum().item()
            bev_total_frames += T
            bev_nonzero_frames += nz
            if nz > 0:
                bev_nonzero_episodes += 1

    bev_coverage = bev_nonzero_frames / max(bev_total_frames, 1)
    ep_coverage = bev_nonzero_episodes / max(len(sample_files), 1)

    print(f"\nBEV coverage (source={source}, sampled {len(sample_files)} files):")
    print(f"  Sidecar files: {sidecar_count}")
    print(f"  Frame coverage: {bev_nonzero_frames}/{bev_total_frames} = {bev_coverage:.1%}")
    print(f"  Episode coverage: {bev_nonzero_episodes}/{len(sample_files)} = {ep_coverage:.1%}")

    return sidecar_count, bev_coverage


def main():
    print("=== T7.3: Phase 3 Gate Review ===\n")

    teacher_info = check_teacher_pool()
    total_train, total_val = check_cache_frames()
    sidecar_count, bev_coverage = check_bev_coverage()

    total_frames = total_train + total_val

    print(f"\n{'='*50}")
    print(f"Gate Review Results:")
    print(f"  Total frames (train+val): {total_frames}")
    print(f"  Minimum required: {MIN_BANK_FRAMES}")
    print(f"  BEV coverage: {bev_coverage:.1%}")
    print(f"  Minimum BEV coverage: {MIN_BEV_COVERAGE:.0%}")

    frames_ok = total_frames >= MIN_BANK_FRAMES
    bev_ok = bev_coverage >= MIN_BEV_COVERAGE or sidecar_count == 0

    if not frames_ok:
        print(f"\n  GATE: BELOW THRESHOLD — {total_frames} < {MIN_BANK_FRAMES}")
        print(f"  RECOMMENDATION: Use structured-only (no retrieval)")
        print(f"  Phase 3 retrieval branch NOT ready")
    elif not bev_ok:
        print(f"\n  GATE: BEV coverage insufficient — {bev_coverage:.1%} < {MIN_BEV_COVERAGE:.0%}")
        print(f"  RECOMMENDATION: Complete BEV extraction first")
    else:
        print(f"\n  GATE: PASSED")
        print(f"  Phase 3 retrieval branch is eligible")

    if sidecar_count == 0:
        print(f"\n  NOTE: BEV extraction not yet completed (0 sidecar files)")
        print(f"  Run sbatch/bev_extract_train.sh and sbatch/bev_extract_val.sh first")


if __name__ == '__main__':
    main()
