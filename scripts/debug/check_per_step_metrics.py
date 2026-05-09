#!/usr/bin/env python3
"""T3: Audit per_step_metrics quality in cache.

Scans cache/frames/uniad/*.pt and reports:
  - Total frames, non-zero ratio, all-zero ratio
  - Per-episode stats for episodes with high all-zero rate
  - Sample key mismatch analysis against eval.json
"""

import json
import os
import pickle
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / "cache" / "frames" / "uniad"
SIM_ROOT = PROJECT_ROOT / "links" / "outputs" / "simulation" / "iteropt_baseline_uniad"


def audit_cache():
    pt_files = sorted(CACHE_DIR.glob("*.pt"))
    if not pt_files:
        print(f"No .pt files found in {CACHE_DIR}")
        sys.exit(1)

    total_frames = 0
    nonzero_frames = 0
    allzero_frames = 0
    episodes_with_high_zero = []

    for pt_file in pt_files:
        cache = torch.load(pt_file, map_location='cpu', weights_only=False)
        metrics = cache.get('per_step_metrics')
        if metrics is None:
            print(f"  WARNING: {pt_file.name} has no per_step_metrics")
            continue

        T = metrics.shape[0]
        total_frames += T
        nz = (metrics.abs().sum(dim=1) > 0).sum().item()
        nonzero_frames += nz
        az = T - nz
        allzero_frames += az

        if T > 0 and nz < T * 0.5:
            episodes_with_high_zero.append((pt_file.name, nz, T))

    print(f"Cache directory: {CACHE_DIR}")
    print(f"Total episodes: {len(pt_files)}")
    print(f"Total frames:   {total_frames}")
    print(f"Non-zero:       {nonzero_frames} ({100*nonzero_frames/max(total_frames,1):.1f}%)")
    print(f"All-zero:       {allzero_frames} ({100*allzero_frames/max(total_frames,1):.1f}%)")

    if episodes_with_high_zero:
        print(f"\nEpisodes with >50% all-zero frames ({len(episodes_with_high_zero)} total):")
        for name, nz, T in episodes_with_high_zero[:20]:
            print(f"  {name}: {nz}/{T} non-zero ({100*nz/T:.0f}%)")

    return total_frames, nonzero_frames, allzero_frames


def sample_key_analysis(num_samples=5):
    """Check a few episodes to see if eval.json detail keys match."""
    print("\n" + "=" * 60)
    print("Sample key analysis (eval.json detail keys vs cache_builder):")

    pt_files = sorted(CACHE_DIR.glob("*.pt"))[:num_samples]
    for pt_file in pt_files:
        scenario = pt_file.stem
        cache = torch.load(pt_file, map_location='cpu', weights_only=False)

        found_eval = False
        for pattern_dir in SIM_ROOT.glob("*"):
            for scenario_dir in pattern_dir.glob("*"):
                for iter_dir in scenario_dir.glob("iter_*"):
                    eval_path = iter_dir / "eval.json"
                    if not eval_path.exists():
                        continue
                    episode_name = f"{scenario_dir.name}"
                    if scenario.startswith(episode_name) or episode_name.startswith(scenario):
                        try:
                            with open(eval_path) as f:
                                eval_data = json.load(f)
                        except Exception:
                            continue

                        details = eval_data.get('details', {})
                        if not details:
                            continue

                        T = cache['per_step_metrics'].shape[0]
                        sample_keys = list(details.keys())[:5]
                        print(f"\n  {scenario}:")
                        print(f"    Cache frames: {T}")
                        print(f"    eval.json detail keys (first 5): {sample_keys}")

                        matches_str_t = sum(1 for t in range(T) if str(t) in details)
                        matches_int_t = sum(1 for t in range(T) if t in details)

                        print(f"    Match str(t):  {matches_str_t}/{T}")
                        print(f"    Match int(t):  {matches_int_t}/{T}")

                        found_eval = True
                        break
                if found_eval:
                    break
            if found_eval:
                break

        if not found_eval:
            print(f"\n  {scenario}: eval.json not found")


def main():
    total, nonzero, allzero = audit_cache()
    sample_key_analysis()

    print("\n" + "=" * 60)
    if total > 0 and allzero / total > 0.30:
        print(f"ALERT: {allzero/total*100:.1f}% all-zero frames. Likely key mismatch issue.")
        print("Consider rebuilding cache with multi-format fallback.")
    else:
        print(f"Metrics quality: {nonzero/max(total,1)*100:.1f}% non-zero. Acceptable.")


if __name__ == "__main__":
    main()
