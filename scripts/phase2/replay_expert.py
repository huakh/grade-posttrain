#!/usr/bin/env python3
"""Phase 2: Replay Expert — EgoSafetyShield replay + disk teacher extraction.

Runs HUGSIM closed-loop episodes with EgoSafetyShield (ego-side safety
correction) and extracts teacher trajectories from disk cache.

IMPORTANT: EgoSafetyShield is an ego-side distance check + braking
correction. It is NOT the NPC-side GlobalSafetyShield from
modified_src/adversarial/safety_shield.py. See plans/ego_npc_audit_errata.md.

Usage:
    # Pilot (5 scenes, verify pipeline)
    python scripts/phase2/replay_expert.py --pilot --n_pilot_scenes 5

    # Full EgoSafetyShield replay (92 train scenes × {attack,standard})
    python scripts/phase2/replay_expert.py --full

Requires GPU + HUGSIM environment.
"""

import argparse
import glob
import json
import logging
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'links'))

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
)
log = logging.getLogger('replay_expert')


def find_scenario_config(scene_id, adv_level):
    """Find matching scenario YAML from links/workdir/configs/baseline."""
    configs_dir = os.path.join(
        PROJECT_ROOT, 'links', 'workdir', 'configs', 'baseline', scene_id)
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


def build_hugsim_cfg(scenario_path):
    """Build OmegaConf config for HUGSIM from scenario YAML."""
    from omegaconf import OmegaConf

    configs_dir = os.path.join(PROJECT_ROOT, 'links', 'configs_sim')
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
        raise FileNotFoundError(f"3DGS model config: {model_cfg_path}")
    cfg.update(OmegaConf.load(model_cfg_path))
    return cfg


def get_ad_path(cfg, ad_model):
    """Resolve AD client launch script path."""
    key = f'{ad_model}_path'
    path = getattr(cfg.base, key, None)
    if path is None:
        raise ValueError(f"cfg.base.{key} not found in base config")
    if not os.path.exists(path):
        raise FileNotFoundError(f"AD client not found: {path}")
    return path


class EgoSafetyShield:
    """Safety shield for ego planned trajectory correction.

    Checks planned trajectory against NPC positions and applies
    corrections (braking) when collision is imminent.

    IMPORTANT: This is an ego-side safety correction. It is completely
    unrelated to the NPC-side GlobalSafetyShield in
    modified_src/adversarial/safety_shield.py, which only modifies NPC
    trajectories and never touches ego.
    """

    def __init__(self, safe_dist=3.0, brake_factor=0.3):
        self.safe_dist = safe_dist
        self.brake_factor = brake_factor

    def correct(self, plan_traj, ego_pos, ego_yaw, npc_boxes):
        """Apply safety correction to planned trajectory.

        Args:
            plan_traj: (6, 2) ego/LiDAR frame trajectory
            ego_pos: (x, y) global ego position
            ego_yaw: ego heading in radians
            npc_boxes: list of NPC bounding boxes [x,y,z,w,l,h,yaw,...]

        Returns:
            corrected_traj: (6, 2), was_corrected: bool
        """
        if not npc_boxes or len(npc_boxes) == 0:
            return plan_traj.copy(), False

        cos_y = np.cos(ego_yaw)
        sin_y = np.sin(ego_yaw)

        corrected = plan_traj.copy()
        was_corrected = False

        for k in range(plan_traj.shape[0]):
            local_x, local_y = plan_traj[k]
            global_x = ego_pos[0] + local_x * cos_y - local_y * sin_y
            global_y = ego_pos[1] + local_x * sin_y + local_y * cos_y

            for npc in npc_boxes:
                npc_x, npc_y = npc[0], npc[1]
                dist = np.sqrt((global_x - npc_x)**2 + (global_y - npc_y)**2)
                if dist < self.safe_dist:
                    scale = max(self.brake_factor,
                                dist / self.safe_dist)
                    corrected[k:, 0] *= scale
                    was_corrected = True
                    break

        return corrected, was_corrected


class ReplayExpert:
    """EgoSafetyShield replay + disk teacher extraction for HUGSIM episodes.

    Entry points:
        run_ego_shield_replay()  — single episode EgoSafetyShield replay (needs GPU)
        run_batch()              — batch EgoSafetyShield replay
        extract_disk_teachers()  — extract adversarial_survival / cross_model_best /
                                   pre_collision_best / disk_recover_success from cache
        build_teacher_pool()     — build complete teacher pool (disk + replay)
    """

    def __init__(self, cache_dir, output_dir, ad_model='uniad',
                 cuda_id='0'):
        self.cache_dir = Path(cache_dir).resolve()
        self.output_dir = Path(output_dir).resolve()
        self.ad_model = ad_model
        self.cuda_id = cuda_id
        self.shield = EgoSafetyShield()

        self.output_dir.mkdir(parents=True, exist_ok=True)

        with open(self.cache_dir / 'split_manifest.json') as f:
            sm = json.load(f)
        self.split_map = sm.get('split_map', {})

        self._manifest = defaultdict(lambda: defaultdict(int))
        self._errors = []

    def get_train_scenes(self):
        """Return sorted list of train scene IDs."""
        return sorted(s for s, sp in self.split_map.items() if sp == 'train')

    def run_ego_shield_replay(self, scene_id, adv_level):
        """Run AD client + apply EgoSafetyShield corrections.

        The AD model outputs plan_traj at each step. We apply the
        EgoSafetyShield (ego-side distance check + braking) and record
        both original and corrected trajectories.

        Returns dict with episode results, or None on failure.
        """
        from modified_src.closed_loop_runner import HugsimCloseloopRunner

        scenario_path = find_scenario_config(scene_id, adv_level)
        if scenario_path is None:
            log.warning("No config for %s/%s", scene_id, adv_level)
            return None

        scenario_name = Path(scenario_path).stem
        episode_dir = os.path.join(
            self.output_dir, '_runs', 'ego_shield', self.ad_model,
            f'{scenario_name}')
        os.makedirs(episode_dir, exist_ok=True)

        try:
            cfg = build_hugsim_cfg(scenario_path)
            ad_path = get_ad_path(cfg, self.ad_model)

            runner = HugsimCloseloopRunner(
                cfg=cfg, output_dir=episode_dir,
                ad_path=ad_path, cuda_id=self.cuda_id,
                raw_dump_enabled=True)
            runner.reset()

            teacher_trajs = []
            step = 0
            max_steps = 400

            while not runner.is_done and step < max_steps:
                obs, info = runner._obs, runner._info

                plan_traj = runner._read_plan_from_ad()
                if plan_traj is None:
                    break

                if hasattr(plan_traj, 'detach'):
                    plan_traj = plan_traj.detach().cpu().numpy()
                plan_traj = np.array(plan_traj, dtype=np.float32)

                ego_box = info.get('ego_box', [0]*7)
                npc_boxes = info.get('obj_boxes', [])
                corrected, was_corrected = self.shield.correct(
                    plan_traj, ego_box[:2], ego_box[6], npc_boxes)

                obs, rc, terminated, truncated, new_info = runner.step(
                    corrected)

                teacher_trajs.append({
                    'original_traj': torch.from_numpy(plan_traj),
                    'corrected_traj': torch.from_numpy(corrected),
                    'was_corrected': was_corrected,
                })
                step += 1

            runner.close()

            if not teacher_trajs:
                return None

            T = len(teacher_trajs)
            result = {
                'trajs': torch.stack(
                    [t['corrected_traj'] for t in teacher_trajs]),
                'flags': torch.full(
                    (T,), 2, dtype=torch.long),  # ego_shield_corrected=2
                'was_corrected': torch.tensor(
                    [t['was_corrected'] for t in teacher_trajs]),
                'original_trajs': torch.stack(
                    [t['original_traj'] for t in teacher_trajs]),
                'scene_id': scene_id,
                'ad_model': self.ad_model,
                'scenario': scenario_name,
                'adv_level': adv_level,
                'termination_reason': runner._info.get(
                    'termination_reason', 'unknown'),
                'rc': runner._info.get('rc', 0.0),
                'has_collision': runner._info.get('collision', False),
                'n_steps': T,
            }
            return result

        except Exception as e:
            log.error("EgoSafetyShield replay failed %s/%s: %s",
                      scene_id, adv_level, e)
            self._errors.append({
                'type': 'ego_shield', 'scene': scene_id,
                'adv_level': adv_level, 'error': str(e),
            })
            return None

    def save_result(self, result, teacher_type='ego_shield'):
        """Save replay result to teacher_pool/{teacher_type}/{ad}/{scenario}.pt"""
        if result is None:
            return

        out_dir = self.output_dir / teacher_type / self.ad_model
        out_dir.mkdir(parents=True, exist_ok=True)

        scenario = result.get('scenario', 'unknown')
        out_path = out_dir / f'{scenario}.pt'
        torch.save(result, out_path)

        self._manifest[teacher_type][result.get('scene_id', 'unknown')] += 1
        log.info("Saved %s/%s/%s.pt (%d frames)",
                 teacher_type, self.ad_model, scenario,
                 result.get('n_steps', 0))

    def run_batch(self, scenes, adv_levels):
        """Run EgoSafetyShield replay for all scene × adv_level combinations."""
        total = len(scenes) * len(adv_levels)
        done = 0
        stats = {'success': 0, 'fail': 0}

        for scene_id in scenes:
            for adv_level in adv_levels:
                done += 1
                log.info("[%d/%d] ego_shield %s/%s",
                         done, total, scene_id, adv_level)

                result = self.run_ego_shield_replay(scene_id, adv_level)
                if result is not None:
                    self.save_result(result, 'ego_shield')
                    stats['success'] += 1
                else:
                    stats['fail'] += 1

        return stats

    def extract_disk_teachers(self, split='train'):
        """Extract teacher labels from disk cache (no GPU needed).

        Builds a TeacherPool from cache data containing:
        - adversarial_survival: ego success under adversarial NPC
        - cross_model_best: best AD model per scenario
        - pre_collision_best: good segments before collision
        - disk_recover_success: any successful episode

        Returns the TeacherPool instance.
        """
        from posttrain.replay_sft_A.teacher_pool import TeacherPool

        log.info("Extracting disk teachers from %s (split=%s, ad=%s)",
                 self.cache_dir, split, self.ad_model)
        pool = TeacherPool(
            cache_dir=str(self.cache_dir),
            teacher_pool_dir=str(self.output_dir),
            ad_model=self.ad_model,
            split=split,
        )
        manifest = pool.save_manifest(str(self.output_dir))
        log.info("Disk teacher extraction complete: %s", manifest)
        return pool

    def build_teacher_pool(self, split='train', adv_levels=None):
        """Build complete teacher pool: disk extraction + replay labels.

        This is the main entry point for Phase 2 teacher preparation.
        1. Extract disk teachers (adversarial_survival, cross_model_best, etc.)
        2. Load ego_shield replay results (if available)
        3. Save manifest and stats

        Returns the TeacherPool instance.
        """
        if adv_levels is None:
            adv_levels = ['attack', 'standard']

        pool = self.extract_disk_teachers(split=split)

        stats = pool.get_stats()
        total_frames = sum(s['frames'] for s in stats.values())
        log.info("=== Teacher Pool Summary ===")
        for src, cnt in stats.items():
            pct = cnt['frames'] / max(total_frames, 1) * 100
            log.info("  %s: %d episodes, %d frames (%.1f%%)",
                     src, cnt['episodes'], cnt['frames'], pct)

        return pool

    def save_manifest(self):
        """Save replay manifest.json with run statistics."""
        manifest = {
            'ad_model': self.ad_model,
            'teacher_counts': {k: dict(v) for k, v in self._manifest.items()},
            'errors': self._errors,
            'total_by_type': {},
        }
        for tt in self._manifest:
            manifest['total_by_type'][tt] = sum(
                self._manifest[tt].values())

        path = self.output_dir / 'replay_manifest.json'
        with open(path, 'w') as f:
            json.dump(manifest, f, indent=2)
        log.info("Replay manifest saved to %s", path)
        return manifest

    def save_replay_log(self, results):
        """Append results to replay_log.jsonl."""
        log_path = self.output_dir / 'replay_log.jsonl'
        with open(log_path, 'a') as f:
            for r in results:
                entry = {
                    'scene_id': r.get('scene_id'),
                    'ad_model': r.get('ad_model'),
                    'adv_level': r.get('adv_level'),
                    'scenario': r.get('scenario'),
                    'n_steps': r.get('n_steps', 0),
                    'termination_reason': r.get('termination_reason'),
                    'rc': float(r.get('rc', 0)),
                    'has_collision': bool(r.get('has_collision', False)),
                    'n_corrected': int(r.get('was_corrected', torch.zeros(1)).sum().item())
                        if 'was_corrected' in r else 0,
                }
                f.write(json.dumps(entry) + '\n')
        log.info("Replay log appended: %d entries -> %s", len(results), log_path)


def parse_args():
    p = argparse.ArgumentParser(description='Phase 2 Replay Expert')
    p.add_argument('--cache_dir', type=str,
                   default=str(PROJECT_ROOT / 'cache'))
    p.add_argument('--output_dir', type=str,
                   default=str(PROJECT_ROOT / 'teacher_pool'))
    p.add_argument('--ad_model', type=str, default='uniad')
    p.add_argument('--cuda_id', type=str, default='0')
    p.add_argument('--adv_levels', type=str, default='attack,standard',
                   help='Comma-separated NPC adversarial levels')
    p.add_argument('--pilot', action='store_true',
                   help='Run pilot mode (small subset)')
    p.add_argument('--full', action='store_true',
                   help='Run full EgoSafetyShield replay')
    p.add_argument('--disk_only', action='store_true',
                   help='Only extract disk teachers (no GPU needed)')
    p.add_argument('--build_pool', action='store_true',
                   help='Build complete teacher pool (disk + replay)')
    p.add_argument('--n_pilot_scenes', type=int, default=5,
                   help='Number of scenes for pilot')
    p.add_argument('--scenes', type=str, default='',
                   help='Comma-separated scene IDs (overrides pilot/full)')
    return p.parse_args()


def main():
    args = parse_args()

    expert = ReplayExpert(
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
        ad_model=args.ad_model,
        cuda_id=args.cuda_id,
    )

    if args.disk_only:
        expert.extract_disk_teachers(split='train')
        return

    if args.build_pool:
        adv_levels = [a.strip() for a in args.adv_levels.split(',')]
        expert.build_teacher_pool(split='train', adv_levels=adv_levels)
        return

    adv_levels = [a.strip() for a in args.adv_levels.split(',')]

    if args.scenes:
        scenes = [s.strip() for s in args.scenes.split(',')]
    elif args.pilot:
        all_train = expert.get_train_scenes()
        scenes = all_train[:args.n_pilot_scenes]
        log.info("Pilot mode: %d scenes: %s", len(scenes), scenes)
    elif args.full:
        scenes = expert.get_train_scenes()
        log.info("Full mode: %d train scenes", len(scenes))
    else:
        log.error("Specify --pilot, --full, --disk_only, or --build_pool")
        return

    total_rollouts = len(scenes) * len(adv_levels)
    log.info("Starting EgoSafetyShield replay: %d scenes x %d adv_levels "
             "= %d rollouts", len(scenes), len(adv_levels), total_rollouts)

    t0 = time.time()
    stats = expert.run_batch(scenes, adv_levels)
    elapsed = time.time() - t0

    manifest = expert.save_manifest()

    log.info("=== Replay Summary ===")
    log.info("Elapsed: %.1f s (%.1f s/rollout)",
             elapsed, elapsed / max(total_rollouts, 1))
    log.info("  ego_shield: success=%d fail=%d",
             stats['success'], stats['fail'])
    if expert._errors:
        log.warning("Errors (%d):", len(expert._errors))
        for e in expert._errors[:10]:
            log.warning("  %s %s/%s: %s",
                        e['type'], e['scene'], e['adv_level'], e['error'])


if __name__ == '__main__':
    main()
