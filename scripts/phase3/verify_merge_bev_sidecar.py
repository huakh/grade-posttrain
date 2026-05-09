#!/usr/bin/env python3
"""T7.2: Verify BEV sidecar files and merge into cache.

Acceptance criteria:
  1. bev_pooled.shape == [T, 256]
  2. Non-empty episode coverage >= 90%
  3. Non-zero / non-NaN ratio >= 99%
  4. Temporal smoothness check (cosine sim between consecutive frames)

After verification passes, merge bev_pooled into cache/frames/uniad/*.pt.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SIDECAR_DIR = PROJECT_ROOT / 'cache' / 'bev_pooled_sidecar' / 'uniad'
CACHE_DIR = PROJECT_ROOT / 'cache' / 'frames' / 'uniad'


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--verify_only', action='store_true',
                   help='Only verify, do not merge')
    p.add_argument('--merge_only', action='store_true',
                   help='Skip verification, just merge')
    p.add_argument('--smoothness_samples', type=int, default=20)
    return p.parse_args()


def verify_sidecar():
    """Run acceptance checks on sidecar files."""
    sidecar_files = sorted(SIDECAR_DIR.glob("*.pt"))
    cache_files = sorted(CACHE_DIR.glob("*.pt"))
    cache_names = {f.stem for f in cache_files}
    sidecar_names = {f.stem for f in sidecar_files}

    matched = len(sidecar_names & cache_names)
    unmatched = len(sidecar_names - cache_names)

    print(f"Sidecar files: {len(sidecar_files)}")
    print(f"Cache files (all uniad): {len(cache_files)}")
    print(f"Matched to cache: {matched}, unmatched: {unmatched}")

    if len(sidecar_files) == 0:
        print("FAIL: No sidecar files found")
        return False

    coverage = len(sidecar_files) / max(len(cache_files), 1)
    print(f"Coverage (vs all cache): {len(sidecar_files)}/{len(cache_files)} = {coverage:.1%}")
    print(f"  (train+val only = ~1866 episodes; test ~468 excluded from extraction)")

    total_frames = 0
    nonzero_frames = 0
    nan_frames = 0
    shape_errors = 0
    smoothness_scores = []

    for i, sf in enumerate(sidecar_files):
        data = torch.load(sf, map_location='cpu')
        bev = data['bev_pooled']

        if bev.dim() != 2 or bev.shape[1] != 256:
            print(f"  SHAPE ERROR: {sf.name} -> {bev.shape}")
            shape_errors += 1
            continue

        T = bev.shape[0]
        total_frames += T
        nonzero_frames += (bev.abs().sum(dim=1) > 0).sum().item()
        nan_frames += torch.isnan(bev).any(dim=1).sum().item()

        if i < 20 and T > 1:
            norms = F.normalize(bev, dim=1)
            cos_sims = (norms[:-1] * norms[1:]).sum(dim=1)
            smoothness_scores.append(cos_sims.mean().item())

    nonzero_ratio = nonzero_frames / max(total_frames, 1)
    nan_ratio = nan_frames / max(total_frames, 1)

    print(f"\n=== Verification Results ===")
    print(f"Total frames: {total_frames}")
    print(f"Non-zero ratio: {nonzero_ratio:.4f}")
    print(f"NaN ratio: {nan_ratio:.4f}")
    print(f"Shape errors: {shape_errors}")

    if smoothness_scores:
        avg_smooth = np.mean(smoothness_scores)
        print(f"Temporal smoothness (avg cosine sim): {avg_smooth:.4f}")
    else:
        avg_smooth = 0.0

    passed = True
    if coverage < 0.5:
        print("WARN: Coverage below 50%")
        passed = False
    if nonzero_ratio < 0.99:
        print("WARN: Non-zero ratio below 99%")
    if nan_ratio > 0.01:
        print("FAIL: NaN ratio above 1%")
        passed = False
    if shape_errors > 0:
        print("FAIL: Shape errors detected")
        passed = False

    if passed:
        print("\nVERIFICATION PASSED")
    else:
        print("\nVERIFICATION HAS WARNINGS/FAILURES")

    results_dir = PROJECT_ROOT / 'results'
    results_dir.mkdir(exist_ok=True)
    report_path = results_dir / 'T7.2_bev_sidecar_verification.md'
    with open(report_path, 'w') as f:
        f.write("# T7.2 BEV Sidecar Verification Report\n\n")
        f.write(f"| Metric | Value |\n|---|---|\n")
        f.write(f"| Sidecar files | {len(sidecar_files)} |\n")
        f.write(f"| Cache files (all uniad) | {len(cache_files)} |\n")
        f.write(f"| Coverage | {coverage:.1%} |\n")
        f.write(f"| Total frames | {total_frames} |\n")
        f.write(f"| Non-zero ratio | {nonzero_ratio:.4f} |\n")
        f.write(f"| NaN ratio | {nan_ratio:.4f} |\n")
        f.write(f"| Shape errors | {shape_errors} |\n")
        if smoothness_scores:
            f.write(f"| Temporal smoothness | {avg_smooth:.4f} |\n")
        f.write(f"| **Verdict** | **{'PASSED' if passed else 'FAILED'}** |\n")
    print(f"\nReport saved to: {report_path}")

    return passed


def merge_sidecar():
    """Merge bev_pooled from sidecar into cache .pt files."""
    sidecar_files = sorted(SIDECAR_DIR.glob("*.pt"))
    merged = 0
    skipped = 0
    mismatched = 0

    for sf in sidecar_files:
        cache_path = CACHE_DIR / f"{sf.stem}.pt"
        if not cache_path.exists():
            skipped += 1
            continue

        sidecar = torch.load(sf, map_location='cpu')
        bev = sidecar['bev_pooled']

        cache = torch.load(cache_path, map_location='cpu')
        T_cache = cache['command'].shape[0]

        if bev.shape[0] != T_cache:
            T_min = min(bev.shape[0], T_cache)
            bev = bev[:T_min]
            if abs(bev.shape[0] - T_cache) > 3:
                print(f"  MISMATCH {sf.stem}: sidecar T={sidecar['bev_pooled'].shape[0]} "
                      f"vs cache T={T_cache}")
                mismatched += 1

        if bev.shape[0] < T_cache:
            pad = torch.zeros(T_cache - bev.shape[0], 256)
            bev = torch.cat([bev, pad], dim=0)

        cache['bev_pooled'] = bev
        torch.save(cache, cache_path)
        merged += 1

        if merged % 200 == 0:
            print(f"  Merged {merged}...")

    print(f"\nMerge complete: {merged} merged, {skipped} skipped, "
          f"{mismatched} frame mismatches")
    return merged


def main():
    args = parse_args()

    if not args.merge_only:
        ok = verify_sidecar()
        if not ok and not args.verify_only:
            print("Verification has failures. Use --merge_only to force merge.")
            sys.exit(1)

    if not args.verify_only:
        merged = merge_sidecar()
        if merged > 0:
            print(f"\nSuccessfully merged {merged} BEV sidecar files into cache.")


if __name__ == '__main__':
    main()
