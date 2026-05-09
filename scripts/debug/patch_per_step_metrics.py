#!/usr/bin/env python3
"""Patch per_step_metrics in existing cache .pt files using eval.json data.

Fixes the all-zero bug caused by cache_builder using str(t) while
eval.json uses timestamp keys like "0.25", "0.5", etc.

Strategy: build a scenario->eval.json index first (O(1) lookups), then
iterate cache files once.
"""

import json
import re
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / "cache" / "frames" / "uniad"
SIM_ROOTS = [
    PROJECT_ROOT / "links" / "outputs" / "simulation" / "uniad",
    PROJECT_ROOT / "links" / "outputs" / "simulation" / "iteropt_baseline_uniad",
]


def build_eval_index():
    """Build scenario_name -> eval.json path index (once).

    Scans both flat (uniad/) and nested (iteropt_baseline_uniad/) layouts.
    """
    index = {}

    # Flat layout: uniad/scenario_name/eval.json
    flat_root = SIM_ROOTS[0]
    if flat_root.exists():
        for scenario_dir in flat_root.iterdir():
            if not scenario_dir.is_dir():
                continue
            eval_path = scenario_dir / "eval.json"
            if eval_path.exists():
                index[scenario_dir.name] = eval_path

    # Nested layout: iteropt_baseline_uniad/scene-XXXX/scenario/iter_XX/eval.json
    nested_root = SIM_ROOTS[1]
    if nested_root.exists():
        for scene_dir in nested_root.iterdir():
            if not scene_dir.is_dir():
                continue
            for scenario_dir in scene_dir.iterdir():
                if not scenario_dir.is_dir():
                    continue
                if scenario_dir.name in index:
                    continue
                best_iter = None
                best_eval = None
                for iter_dir in scenario_dir.iterdir():
                    if not iter_dir.is_dir():
                        continue
                    eval_path = iter_dir / "eval.json"
                    if eval_path.exists():
                        iter_num = -1
                        m = re.search(r'iter_(\d+)', iter_dir.name)
                        if m:
                            iter_num = int(m.group(1))
                        if best_iter is None or iter_num > best_iter:
                            best_iter = iter_num
                            best_eval = eval_path
                if best_eval is not None:
                    index[scenario_dir.name] = best_eval

    return index


def extract_metrics(eval_path, num_frames):
    """Extract per-frame metrics from eval.json using timestamp keys."""
    with open(eval_path) as f:
        eval_data = json.load(f)
    details = eval_data.get('details', {})
    ep_meta = eval_data.get('episode_meta', {})

    metrics = []
    matched = 0
    for t in range(num_frames):
        ts = (t + 1) * 0.25
        candidate_keys = [str(round(ts, 2)), str(ts), str(t), t]
        detail = {}
        for ck in candidate_keys:
            if ck in details:
                detail = details[ck]
                matched += 1
                break
        m = [
            detail.get('nc', 0), detail.get('dac', 0),
            detail.get('ttc', 0), detail.get('c', 0),
            detail.get('pdms', 0),
        ]
        metrics.append(m)

    collision_step = -1
    if ep_meta.get('termination_reason') == 'collision':
        collision_step = num_frames - 1

    return torch.tensor(metrics, dtype=torch.float32), matched, collision_step


def strip_run_suffix(name):
    return re.sub(r'_run\d+$', '', name)


def main():
    print("Building eval.json index...")
    eval_index = build_eval_index()
    print(f"  Indexed {len(eval_index)} scenarios")

    pt_files = sorted(CACHE_DIR.glob("*.pt"))
    print(f"Processing {len(pt_files)} cache files...")

    patched = 0
    skipped_no_eval = 0
    total_frames = 0
    total_matched = 0

    for i, pt_file in enumerate(pt_files):
        scenario = pt_file.stem
        scenario_base = strip_run_suffix(scenario)

        eval_path = eval_index.get(scenario_base) or eval_index.get(scenario)
        if eval_path is None:
            skipped_no_eval += 1
            continue

        cache = torch.load(pt_file, map_location='cpu', weights_only=False)
        T = cache['per_step_metrics'].shape[0]
        total_frames += T

        new_metrics, matched, collision_step = extract_metrics(eval_path, T)
        total_matched += matched

        old_nonzero = (cache['per_step_metrics'].abs().sum(dim=1) > 0).sum().item()
        new_nonzero = (new_metrics.abs().sum(dim=1) > 0).sum().item()

        changed = False
        if new_nonzero > old_nonzero:
            cache['per_step_metrics'] = new_metrics
            changed = True
        if collision_step >= 0 and cache.get('collision_step', -1) < 0:
            cache['collision_step'] = collision_step
            changed = True
        if changed:
            torch.save(cache, pt_file)
            patched += 1

        if (i + 1) % 200 == 0:
            print(f"  [{i+1}/{len(pt_files)}] patched={patched} matched_frames={total_matched}")

    print(f"\nDone.")
    print(f"  Patched:           {patched}")
    print(f"  Skipped (no eval): {skipped_no_eval}")
    print(f"  Total frames:      {total_frames}")
    print(f"  Matched frames:    {total_matched} ({100*total_matched/max(total_frames,1):.1f}%)")

    # Verify a sample
    sample_files = sorted(CACHE_DIR.glob("*.pt"))[:3]
    print("\nSample verification:")
    for f in sample_files:
        c = torch.load(f, map_location='cpu', weights_only=False)
        m = c['per_step_metrics']
        nz = (m.abs().sum(dim=1) > 0).sum().item()
        print(f"  {f.name}: {nz}/{m.shape[0]} non-zero")


if __name__ == "__main__":
    main()
