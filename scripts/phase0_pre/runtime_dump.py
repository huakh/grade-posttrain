#!/usr/bin/env python3
"""Phase 0-Pre: Runtime plan dump for label recovery analysis.

Re-runs selected episodes through the HUGSIM closed-loop simulator
with raw_plan_dump enabled, capturing the native (6,2) ego/LiDAR
plan_traj alongside the normal disk-saved (5,3) global trajectory.

Usage:
    # Smoke test — 1 uniad episode only
    python scripts/phase0_pre/runtime_dump.py \
        --max_episodes 1 --ad_models uniad

    # Full 120-episode run
    python scripts/phase0_pre/runtime_dump.py

    # Dry run — list episodes without executing
    python scripts/phase0_pre/runtime_dump.py --dry_run
"""

import argparse
import glob
import json
import os
import pickle
import random
import re
import sys
import traceback
from pathlib import Path

POSTTRAIN_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(POSTTRAIN_ROOT, 'links'))
sys.path.insert(0, POSTTRAIN_ROOT)

ADV_LEVELS_PRE = ['attack', 'standard', 'mild']
AD_MODELS_PRE = ['uniad', 'vad']


# ---------------------------------------------------------------------------
# Scenario config discovery
# ---------------------------------------------------------------------------

def find_scenario_config(scene_id, adv_level):
    """Find a matching scenario YAML config from links/workdir/configs/baseline.

    Now that AdversarialController is registered in agent_controller, all
    adv_levels (attack, idm, mild, standard, …) can be used directly with
    their native configs.

    Search order:
      1. Exact adv_level match with 1npc prefix
      2. Exact adv_level match (any npc config)
      3. Fallback to any 1npc 'attack' config (last resort)
      4. Any config for the scene
    Returns path or None.
    """
    configs_dir = os.path.join(
        POSTTRAIN_ROOT, 'links', 'workdir', 'configs', 'baseline', scene_id)
    if not os.path.isdir(configs_dir):
        return None

    exact = sorted(glob.glob(
        os.path.join(configs_dir, f'{scene_id}_*_{adv_level}.yaml')))
    if exact:
        one_npc = [m for m in exact if '_1npc_' in m]
        return one_npc[0] if one_npc else exact[0]

    fallback = sorted(glob.glob(
        os.path.join(configs_dir, f'{scene_id}_1npc_*_attack.yaml')))
    if fallback:
        return fallback[0]

    all_cfgs = sorted(glob.glob(os.path.join(configs_dir, '*.yaml')))
    if all_cfgs:
        one_npc = [m for m in all_cfgs if '_1npc_' in m]
        return one_npc[0] if one_npc else all_cfgs[0]

    return None


def build_hugsim_cfg(hugsim_root, scenario_path):
    """Build the full OmegaConf config by merging scenario + base + camera + kinematic."""
    from omegaconf import OmegaConf

    configs_dir = os.path.join(POSTTRAIN_ROOT, 'links', 'configs_sim')
    base_path = os.path.join(configs_dir, 'nuscenes_base_local.yaml')
    camera_path = os.path.join(configs_dir, 'nuscenes_camera.yaml')
    kinematic_path = os.path.join(configs_dir, 'kinematic.yaml')

    for p in [base_path, camera_path, kinematic_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing config: {p}")

    cfg = OmegaConf.merge(
        {"scenario": OmegaConf.load(scenario_path)},
        {"base": OmegaConf.load(base_path)},
        {"camera": OmegaConf.load(camera_path)},
        {"kinematic": OmegaConf.load(kinematic_path)},
    )

    model_dir = os.path.join(cfg.base.model_base, cfg.scenario.scene_name)
    model_cfg_path = os.path.join(model_dir, 'cfg.yaml')
    if not os.path.exists(model_cfg_path):
        raise FileNotFoundError(
            f"3DGS model config not found: {model_cfg_path}")
    cfg.update(OmegaConf.load(model_cfg_path))

    return cfg


def get_ad_path(cfg, ad_model):
    """Resolve AD client launch script path from base config."""
    key = f'{ad_model}_path'
    path = getattr(cfg.base, key, None)
    if path is None:
        raise ValueError(
            f"cfg.base.{key} not found — "
            f"check nuscenes_base_local.yaml for '{key}'")
    if not os.path.exists(path):
        raise FileNotFoundError(f"AD client script not found: {path}")
    return path


# ---------------------------------------------------------------------------
# Scene / episode discovery (unchanged logic)
# ---------------------------------------------------------------------------

def discover_all_scenes(simulation_root):
    scene_ids = set()
    for ad_model in AD_MODELS_PRE:
        ad_dir = os.path.join(simulation_root, ad_model)
        if not os.path.isdir(ad_dir):
            continue
        for entry in os.listdir(ad_dir):
            m = re.match(r'(scene-\d+)', entry)
            if m:
                scene_ids.add(m.group(1))
    return sorted(scene_ids)


def find_episode_dir(simulation_root, ad_model, scene_id, adv_level):
    ad_dir = os.path.join(simulation_root, ad_model)
    pattern = os.path.join(ad_dir, f'{scene_id}_*_{adv_level}*')
    matches = sorted(glob.glob(pattern))
    non_run = [m for m in matches if not re.search(r'_run[2-9]', m)]
    if non_run:
        return non_run[0]
    return matches[0] if matches else None


def sample_scenes(all_scenes, n, seed):
    rng = random.Random(seed)
    return sorted(rng.sample(all_scenes, min(n, len(all_scenes))))


def build_episode_list(simulation_root, scenes, adv_levels, ad_models):
    episodes = []
    missing = []
    for scene_id in scenes:
        for adv_level in adv_levels:
            for ad_model in ad_models:
                ep_dir = find_episode_dir(
                    simulation_root, ad_model, scene_id, adv_level)
                if ep_dir is not None:
                    episodes.append((ad_model, scene_id, adv_level, ep_dir))
                else:
                    missing.append((ad_model, scene_id, adv_level))
    return episodes, missing


# ---------------------------------------------------------------------------
# Core: run one episode with raw dump
# ---------------------------------------------------------------------------

def run_episode_with_dump(episode_dir, output_dir, ad_model, scene_id,
                          adv_level, hugsim_root, cuda_id='0'):
    """Re-run a single episode with raw_plan_dump enabled.

    Returns (success: bool, n_dump_files: int).
    """
    from modified_src.closed_loop_runner import HugsimCloseloopRunner

    scenario_path = find_scenario_config(scene_id, adv_level)
    if scenario_path is None:
        print(f"  FAIL: no scenario config found for "
              f"{scene_id}/{adv_level} in links/workdir/configs/baseline/")
        return False, 0

    print(f"  Scenario config: {os.path.basename(scenario_path)}")

    cfg = build_hugsim_cfg(hugsim_root, scenario_path)
    ad_path = get_ad_path(cfg, ad_model)

    print(f"  AD client:       {ad_path}")
    print(f"  Output:          {output_dir}")

    cfg.base.output_dir = os.path.dirname(output_dir)

    runner = HugsimCloseloopRunner(
        cfg=cfg,
        output_dir=output_dir,
        ad_path=ad_path,
        cuda_id=cuda_id,
        raw_dump_enabled=True,
    )

    try:
        runner.reset()
        while not runner.is_done:
            runner.step()

        runner.save_episode()
        runner.save_shield_log()
    finally:
        runner.close()

    dump_dir = os.path.join(output_dir, '_raw_plan_dump')
    dump_files = list(glob.glob(os.path.join(dump_dir, '*.pkl')))
    n_files = len(dump_files)

    if n_files == 0:
        print(f"  FAIL: 0 dump .pkl files in {dump_dir}")
        return False, 0

    sample = dump_files[0]
    with open(sample, 'rb') as f:
        arr = pickle.load(f)
    print(f"  OK: {n_files} dump files, sample shape = "
          f"{arr.shape if hasattr(arr, 'shape') else type(arr)}")
    return True, n_files


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Phase 0-Pre: runtime plan dump')
    parser.add_argument('--hugsim_root', type=str,
                        default='/home/huakanghui/code/HUGSIM')
    parser.add_argument('--posttrain_root', type=str,
                        default=POSTTRAIN_ROOT)
    parser.add_argument('--n_scenes', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--adv_levels', type=str,
                        default='attack,standard,mild')
    parser.add_argument('--ad_models', type=str, default='uniad,vad')
    parser.add_argument('--output_dir', type=str,
                        default='audit/raw_plan_dump')
    parser.add_argument('--cuda_id', type=str, default='0')
    parser.add_argument('--max_episodes', type=int, default=0,
                        help='Limit total episodes (0 = no limit)')
    parser.add_argument('--dry_run', action='store_true',
                        help='Only print episode list without running')
    args = parser.parse_args()

    simulation_root = os.path.join(
        args.posttrain_root, 'links', 'outputs', 'simulation')
    output_dir = os.path.join(args.posttrain_root, args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    adv_levels = args.adv_levels.split(',')
    ad_models = args.ad_models.split(',')

    all_scenes = discover_all_scenes(simulation_root)
    print(f"Discovered {len(all_scenes)} unique scenes across "
          f"{', '.join(ad_models)}")

    sampled = sample_scenes(all_scenes, args.n_scenes, args.seed)
    print(f"Sampled {len(sampled)} scenes (seed={args.seed}): "
          f"{sampled[:5]}... ({len(sampled)} total)")

    episodes, missing = build_episode_list(
        simulation_root, sampled, adv_levels, ad_models)

    if args.max_episodes > 0:
        episodes = episodes[:args.max_episodes]
        print(f"\n--max_episodes={args.max_episodes}: "
              f"truncated to {len(episodes)} episodes")

    print(f"\nEpisode plan: {len(episodes)} episodes to run "
          f"({len(missing)} combinations not found on disk)")
    if missing and len(missing) <= 10:
        print(f"  Missing: {missing}")

    manifest = {
        'n_scenes': len(sampled),
        'scenes': sampled,
        'adv_levels': adv_levels,
        'ad_models': ad_models,
        'seed': args.seed,
        'total_episodes': len(episodes),
        'max_episodes': args.max_episodes,
        'missing_combinations': len(missing),
        'episodes': [
            {'ad_model': ad, 'scene_id': sc, 'adv_level': al,
             'source_dir': ep}
            for ad, sc, al, ep in episodes
        ],
    }
    manifest_path = os.path.join(output_dir, 'dump_manifest.json')
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)
    print(f"Manifest written to {manifest_path}")

    if args.dry_run:
        print("\n[DRY RUN] Listing episodes without executing:")
        for i, (ad, sc, al, ep) in enumerate(episodes):
            scenario_cfg = find_scenario_config(sc, al)
            tag = 'OK' if scenario_cfg else 'NO-CFG'
            print(f"  [{i+1:3d}] [{tag}] {ad}/{sc}/{al} "
                  f"-> {os.path.basename(ep)}")
        has_cfg = sum(1 for _, sc, al, _ in episodes
                      if find_scenario_config(sc, al))
        print(f"\n{has_cfg}/{len(episodes)} episodes have scenario configs.")
        return

    completed = 0
    failed = 0
    total_dumps = 0

    for i, (ad_model, scene_id, adv_level, ep_dir) in enumerate(episodes):
        ep_output = os.path.join(output_dir, ad_model, scene_id, adv_level)
        os.makedirs(ep_output, exist_ok=True)
        print(f"\n{'='*60}")
        print(f"[{i+1}/{len(episodes)}] {ad_model}/{scene_id}/{adv_level}")
        print(f"  Source: {os.path.basename(ep_dir)}")
        try:
            ok, n_files = run_episode_with_dump(
                ep_dir, ep_output, ad_model, scene_id, adv_level,
                args.hugsim_root, args.cuda_id)
            if ok:
                completed += 1
                total_dumps += n_files
            else:
                failed += 1
        except Exception as e:
            print(f"  ERROR: {e}")
            traceback.print_exc()
            failed += 1

    print(f"\n{'='*60}")
    print(f"Phase 0-Pre Runtime Dump Summary")
    print(f"{'='*60}")
    print(f"  Completed: {completed}")
    print(f"  Failed:    {failed}")
    print(f"  Total:     {len(episodes)}")
    print(f"  Dump files produced: {total_dumps}")

    if completed == 0 and len(episodes) > 0:
        print(f"\n  >>> BLOCKED: No episodes completed successfully. <<<")
        sys.exit(1)
    elif failed > 0:
        print(f"\n  >>> WARNING: {failed} episodes failed. "
              f"Check logs above. <<<")
    else:
        print(f"\n  >>> ALL OK <<<")


if __name__ == '__main__':
    main()
