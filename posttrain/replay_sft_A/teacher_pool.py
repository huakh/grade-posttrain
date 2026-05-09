"""Phase 2: TeacherPool — manages teacher labels from multiple ego-centric sources.

Teacher priority (highest to lowest):
  P0: adversarial_survival  — ego success under NPC adversarial conditions
  P1: cross_model_best      — best AD model trajectory for same scenario
  P2: ego_shield_corrected  — EgoSafetyShield replay (NOT NPC GlobalSafetyShield)
  P3: pre_collision_best    — good segments before collision in failed episodes
  P4: disk_recover_success  — any successful episode (NPC=IDM downweighted)

All trajectories are (6, 2) in ego/LiDAR frame.
See plans/ego_npc_audit_errata.md for the full ego/NPC audit.
"""

import json
import logging
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

log = logging.getLogger(__name__)

TEACHER_PRIORITY = [
    'adversarial_survival',
    'cross_model_best',
    'ego_shield_corrected',
    'pre_collision_best',
    'disk_recover_success',
]

TEACHER_FLAG_MAP = {
    'adversarial_survival': 0,
    'cross_model_best': 1,
    'ego_shield_corrected': 2,
    'pre_collision_best': 3,
    'disk_recover_success': 4,
    'adaptive_cross_model': 5,
    'none': 6,
}

NPC_DIFFICULTY_WEIGHT = {
    'attack': 1.5,
    'standard': 1.2,
    'mild': 0.8,
    'idm': 0.3,
    'aggressive': 1.5,
    'extreme': 1.5,
}

ADVERSARIAL_ADV_LEVELS = ['attack', 'standard', 'mild', 'aggressive', 'extreme']

_SCENARIO_KEY_RE = re.compile(
    r'^(scene-\d+_\d+npc_.+?)_(attack|standard|mild|idm|aggressive|extreme|agg)(?:_run\d+)?$')


def derive_scenario_key(scenario: str) -> str:
    """Derive a stable key: scene + NPC layout + adv_level (strip _runN).

    Examples:
        'scene-0001_1npc_frontleft_attack_run1' -> 'scene-0001_1npc_frontleft_attack'
        'scene-0001_1npc_frontleft_mild'        -> 'scene-0001_1npc_frontleft_mild'
        'scene-0001_1npc_rearright_idm_run3'    -> 'scene-0001_1npc_rearright_idm'

    This groups episodes with the same NPC layout + adv_level together,
    so cross-model comparisons only mix runs with identical NPC geometry.
    """
    m = _SCENARIO_KEY_RE.match(scenario)
    if m:
        return f"{m.group(1)}_{m.group(2)}"
    run_re = re.match(r'^(.+?)_run\d+$', scenario)
    if run_re:
        return run_re.group(1)
    return scenario


def scenario_key_without_adv(scenario: str) -> str:
    """Strip adv_level (and _runN) to get scene + NPC layout only."""
    sk = derive_scenario_key(scenario)
    for suffix in ('_attack', '_standard', '_mild', '_idm',
                    '_aggressive', '_extreme', '_agg'):
        if sk.endswith(suffix):
            return sk[:-len(suffix)]
    return sk


class TeacherPool:
    """Unified teacher label manager for Phase 2 Replay-SFT.

    All teacher sources are ego-centric. NPC-side modules
    (GlobalSafetyShield, HardConstraintGuard, IDMPlanner, etc.)
    are never used as teacher sources.
    """

    def __init__(self, cache_dir, teacher_pool_dir, ad_model='uniad',
                 split='train'):
        self.cache_dir = Path(cache_dir)
        self.teacher_pool_dir = Path(teacher_pool_dir)
        self.ad_model = ad_model
        self.split = split

        self.meta = pd.read_parquet(self.cache_dir / 'meta_index.parquet')

        self._disk_labels = {}
        self._replay_labels = {}
        self._coverage = defaultdict(set)
        self._stats_detail = defaultdict(lambda: {'episodes': 0, 'frames': 0})
        self._idm_source_frames = 0
        self._total_frames = 0

        self._load_adversarial_survival()
        self._load_cross_model_best()
        self._load_pre_collision_best()
        self._load_disk_recover_success()
        self._load_ego_shield_replay()
        self._report_coverage()

    def _load_adversarial_survival(self):
        """P0: Extract ego trajectories from successful adversarial episodes.

        NPC={attack,standard,mild} (adversarial conditions) where ego
        completed the route successfully.
        """
        filt = (
            (self.meta['split'] == self.split) &
            (self.meta['adv_level'].isin(ADVERSARIAL_ADV_LEVELS)) &
            (self.meta['ad_model'] == self.ad_model) &
            (self.meta['termination_reason'] == 'route_complete') &
            (self.meta['rc'] > 0.8) &
            (self.meta['has_collision'] == False)  # noqa: E712
        )
        success = self.meta[filt]
        n_episodes = 0
        n_frames = 0
        n_skipped = 0

        for _, row in success.iterrows():
            cache_path = self.cache_dir / row['cache_path']
            if not cache_path.exists():
                n_skipped += 1
                continue
            cache = torch.load(cache_path, map_location='cpu',
                               weights_only=False)
            ego_future = self._compute_ego_future_from_l2g(cache)
            if ego_future is None:
                n_skipped += 1
                continue

            scenario = row['scenario']
            sk = derive_scenario_key(scenario)
            key = (self.ad_model, sk)
            T_valid = ego_future.shape[0]
            self._disk_labels[('adversarial_survival', key)] = {
                'trajs': ego_future,
                'flags': torch.full((T_valid,),
                                    TEACHER_FLAG_MAP['adversarial_survival'],
                                    dtype=torch.long),
                'scene_id': row['scene_id'],
                'ad_model': self.ad_model,
                'scenario': scenario,
                'scenario_key': sk,
                'adv_level': row['adv_level'],
                'source': 'adversarial_survival',
                'npc_weight': NPC_DIFFICULTY_WEIGHT.get(
                    row['adv_level'], 1.0),
            }
            self._coverage[row['scene_id']].add('adversarial_survival')
            n_episodes += 1
            n_frames += T_valid
            self._total_frames += T_valid

        self._stats_detail['adversarial_survival'] = {
            'episodes': n_episodes, 'frames': n_frames}
        log.info("adversarial_survival: %d episodes, %d frames, %d skipped",
                 n_episodes, n_frames, n_skipped)

    def _load_cross_model_best(self):
        """P1: For each scenario (scene+NPC layout+adv_level), pick AD model with best PDMS.

        Groups by full scenario name (not just scene_id+adv_level) to
        preserve NPC geometric layout identity. Only from adversarial
        NPC conditions (skip idm).
        """
        filt = (
            (self.meta['split'] == self.split) &
            (self.meta['adv_level'].isin(ADVERSARIAL_ADV_LEVELS)) &
            (self.meta['has_collision'] == False) &  # noqa: E712
            (self.meta['rc'] > 0.5)
        )
        candidates = self.meta[filt]

        n_episodes = 0
        n_frames = 0

        for scenario_name, group in candidates.groupby('scenario'):
            if len(group['ad_model'].unique()) < 2:
                continue

            best_row = group.loc[group['pdms'].idxmax()]
            if best_row['ad_model'] == self.ad_model:
                continue
            if best_row['pdms'] < 0.5:
                continue

            sk = derive_scenario_key(scenario_name)
            key_self = (self.ad_model, sk)
            if ('adversarial_survival', key_self) in self._disk_labels:
                continue

            cache_path = self.cache_dir / best_row['cache_path']
            if not cache_path.exists():
                continue
            cache = torch.load(cache_path, map_location='cpu',
                               weights_only=False)
            ego_future = self._compute_ego_future_from_l2g(cache)
            if ego_future is None:
                continue

            key = (self.ad_model, f'{sk}_xmodel')
            T_valid = ego_future.shape[0]
            self._disk_labels[('cross_model_best', key)] = {
                'trajs': ego_future,
                'flags': torch.full((T_valid,),
                                    TEACHER_FLAG_MAP['cross_model_best'],
                                    dtype=torch.long),
                'scene_id': best_row['scene_id'],
                'ad_model': best_row['ad_model'],
                'scenario': scenario_name,
                'scenario_key': sk,
                'adv_level': best_row['adv_level'],
                'source': 'cross_model_best',
                'source_ad_model': best_row['ad_model'],
                'npc_weight': NPC_DIFFICULTY_WEIGHT.get(
                    best_row['adv_level'], 1.0),
            }
            self._coverage[best_row['scene_id']].add('cross_model_best')
            n_episodes += 1
            n_frames += T_valid
            self._total_frames += T_valid

        self._stats_detail['cross_model_best'] = {
            'episodes': n_episodes, 'frames': n_frames}
        log.info("cross_model_best: %d episodes, %d frames", n_episodes,
                 n_frames)

    def _load_pre_collision_best(self):
        """P3: Extract good driving segments before collision.

        From failed episodes under adversarial NPC conditions,
        find consecutive frames with PDMS > 0.5 before the collision step.
        """
        filt = (
            (self.meta['split'] == self.split) &
            (self.meta['ad_model'] == self.ad_model) &
            (self.meta['has_collision'] == True) &  # noqa: E712
            (self.meta['adv_level'].isin(ADVERSARIAL_ADV_LEVELS))
        )
        collision_eps = self.meta[filt]
        n_segments = 0
        n_frames = 0

        for _, row in collision_eps.iterrows():
            cache_path = self.cache_dir / row['cache_path']
            if not cache_path.exists():
                continue
            cache = torch.load(cache_path, map_location='cpu',
                               weights_only=False)
            collision_step = cache.get('collision_step', -1)
            if isinstance(collision_step, torch.Tensor):
                collision_step = collision_step.item()
            if collision_step < 3:
                continue

            metrics = cache['per_step_metrics']
            segment = self._find_pre_collision_segment(
                metrics, collision_step, min_length=3, pdms_threshold=0.5)
            if segment is None:
                continue

            start_t, end_t = segment
            ego_future = self._compute_ego_future_from_l2g(cache)
            if ego_future is None:
                continue

            seg_end = min(end_t, ego_future.shape[0])
            if seg_end <= start_t:
                continue

            scenario = row['scenario']
            sk = derive_scenario_key(scenario)
            key = (self.ad_model, f'{sk}_precol')
            seg_trajs = ego_future[start_t:seg_end]
            T_seg = seg_trajs.shape[0]

            self._disk_labels[('pre_collision_best', key)] = {
                'trajs': seg_trajs,
                'flags': torch.full((T_seg,),
                                    TEACHER_FLAG_MAP['pre_collision_best'],
                                    dtype=torch.long),
                'scene_id': row['scene_id'],
                'ad_model': self.ad_model,
                'scenario': scenario,
                'scenario_key': sk,
                'adv_level': row['adv_level'],
                'source': 'pre_collision_best',
                'segment_range': (start_t, seg_end),
                'npc_weight': NPC_DIFFICULTY_WEIGHT.get(
                    row['adv_level'], 1.0),
            }
            self._coverage[row['scene_id']].add('pre_collision_best')
            n_segments += 1
            n_frames += T_seg
            self._total_frames += T_seg

        self._stats_detail['pre_collision_best'] = {
            'episodes': n_segments, 'frames': n_frames}
        log.info("pre_collision_best: %d segments, %d frames",
                 n_segments, n_frames)

    def _load_disk_recover_success(self):
        """P4: Any successful episode's ego trajectory (lowest priority).

        NPC=IDM conditions are downweighted (weight=0.3) since they
        represent low-challenge scenarios where ego success is trivial.
        """
        filt = (
            (self.meta['split'] == self.split) &
            (self.meta['ad_model'] == self.ad_model) &
            (self.meta['termination_reason'] == 'route_complete') &
            (self.meta['rc'] > 0.8) &
            (self.meta['has_collision'] == False)  # noqa: E712
        )
        success = self.meta[filt]
        n_episodes = 0
        n_frames = 0

        for _, row in success.iterrows():
            scenario = row['scenario']
            sk = derive_scenario_key(scenario)
            key = (self.ad_model, sk)
            if ('adversarial_survival', key) in self._disk_labels:
                continue

            cache_path = self.cache_dir / row['cache_path']
            if not cache_path.exists():
                continue
            cache = torch.load(cache_path, map_location='cpu',
                               weights_only=False)
            ego_future = self._compute_ego_future_from_l2g(cache)
            if ego_future is None:
                continue

            T_valid = ego_future.shape[0]
            adv_level = row['adv_level']
            npc_w = NPC_DIFFICULTY_WEIGHT.get(adv_level, 1.0)

            self._disk_labels[('disk_recover_success', key)] = {
                'trajs': ego_future,
                'flags': torch.full(
                    (T_valid,),
                    TEACHER_FLAG_MAP['disk_recover_success'],
                    dtype=torch.long),
                'scene_id': row['scene_id'],
                'ad_model': self.ad_model,
                'scenario': scenario,
                'scenario_key': sk,
                'adv_level': adv_level,
                'source': 'disk_recover_success',
                'npc_weight': npc_w,
            }
            self._coverage[row['scene_id']].add('disk_recover_success')
            n_episodes += 1
            n_frames += T_valid
            self._total_frames += T_valid

            if adv_level == 'idm':
                self._idm_source_frames += T_valid

        self._stats_detail['disk_recover_success'] = {
            'episodes': n_episodes, 'frames': n_frames}
        log.info("disk_recover_success: %d episodes, %d frames",
                 n_episodes, n_frames)

    def _load_ego_shield_replay(self):
        """P2: Load EgoSafetyShield replay results from teacher_pool/.

        These are produced by replay_expert.py using EgoSafetyShield
        (a simple ego-side distance check + braking correction),
        NOT the NPC-side GlobalSafetyShield.
        """
        ego_shield_dir = self.teacher_pool_dir / 'ego_shield' / self.ad_model
        if not ego_shield_dir.exists():
            log.info("ego_shield replay directory not found: %s",
                     ego_shield_dir)
            self._stats_detail['ego_shield_corrected'] = {
                'episodes': 0, 'frames': 0}
            return

        n_loaded = 0
        n_frames = 0
        for pt_file in sorted(ego_shield_dir.glob('*.pt')):
            scenario = pt_file.stem
            data = torch.load(pt_file, map_location='cpu',
                              weights_only=False)
            sk = derive_scenario_key(scenario)
            key = (self.ad_model, sk, 'ego_shield_corrected')
            self._replay_labels[key] = data
            scene_id = data.get('scene_id', scenario.split('_')[0])
            self._coverage[scene_id].add('ego_shield_corrected')
            n_loaded += 1
            n_frames += data['trajs'].shape[0]
            self._total_frames += data['trajs'].shape[0]

        self._stats_detail['ego_shield_corrected'] = {
            'episodes': n_loaded, 'frames': n_frames}
        if n_loaded:
            log.info("ego_shield_corrected replay loaded: %d episodes, %d frames",
                     n_loaded, n_frames)

    @staticmethod
    def _find_pre_collision_segment(metrics, collision_step, min_length=3,
                                    pdms_threshold=0.5):
        """Find the longest good segment before collision."""
        T = min(metrics.shape[0], collision_step)
        pdms = metrics[:T, 4]
        if isinstance(pdms, torch.Tensor):
            pdms = pdms.numpy()

        best_start = best_end = -1
        cur_start = -1
        for t in range(T):
            if pdms[t] >= pdms_threshold:
                if cur_start < 0:
                    cur_start = t
            else:
                if cur_start >= 0 and (t - cur_start) >= min_length:
                    if (t - cur_start) > (best_end - best_start):
                        best_start, best_end = cur_start, t
                cur_start = -1
        if cur_start >= 0 and (T - cur_start) >= min_length:
            if (T - cur_start) > (best_end - best_start):
                best_start, best_end = cur_start, T

        if best_start < 0:
            return None
        return (best_start, best_end)

    def _compute_ego_future_from_l2g(self, cache, horizon=6):
        """Compute ego future trajectory from l2g_t and l2g_r_mat.

        For frame t, future points are ego positions at t+1..t+horizon
        transformed to ego/LiDAR frame at time t.

        Returns Tensor[T_valid, 6, 2] or None.
        """
        l2g_t = cache['l2g_t']
        l2g_r = cache['l2g_r_mat']
        T = l2g_t.shape[0]

        if T <= horizon:
            return None

        T_valid = T - horizon
        futures = torch.zeros(T_valid, horizon, 2, dtype=torch.float32)

        for t in range(T_valid):
            ego_pos = l2g_t[t, :2]
            R = l2g_r[t, :2, :2]
            R_inv = R.T

            for k in range(horizon):
                future_pos = l2g_t[t + k + 1, :2]
                relative = future_pos - ego_pos
                local = R_inv @ relative
                futures[t, k] = local

        return futures

    def _report_coverage(self):
        """Report teacher coverage statistics."""
        split_map_path = self.cache_dir / 'split_manifest.json'
        if split_map_path.exists():
            with open(split_map_path) as f:
                sm = json.load(f)
            split_map = sm.get('split_map', {})
            target_scenes = {s for s, sp in split_map.items()
                             if sp == self.split}
        else:
            target_scenes = set(self._coverage.keys())

        covered = set(self._coverage.keys()) & target_scenes
        uncovered = target_scenes - covered
        log.info("Teacher coverage: %d/%d %s scenes covered, %d uncovered",
                 len(covered), len(target_scenes), self.split,
                 len(uncovered))
        if uncovered and len(uncovered) <= 20:
            log.info("  Uncovered scenes: %s", sorted(uncovered))

        source_counts = defaultdict(int)
        for scene_sources in self._coverage.values():
            for s in scene_sources:
                source_counts[s] += 1
        log.info("  Per-source scene counts: %s", dict(source_counts))

        idm_pct = (self._idm_source_frames / max(self._total_frames, 1)) * 100
        log.info("  IDM source frames: %d / %d (%.1f%%)",
                 self._idm_source_frames, self._total_frames, idm_pct)

    def get_labels_for_episode(self, scenario, ad_model):
        """Get merged teacher labels for an episode with priority merging.

        Returns dict: frame_idx -> (traj_6x2, teacher_flag_id, npc_weight)

        Last-write-wins, so iteration order is lowest to highest priority:
          disk_recover_success -> pre_collision_best -> cross_model_best
          -> ego_shield_corrected -> adversarial_survival
        """
        labels = {}
        sk = derive_scenario_key(scenario)

        for source in reversed(TEACHER_PRIORITY):
            if source == 'ego_shield_corrected':
                continue
            for dk, data in self._disk_labels.items():
                src_type, src_key = dk
                if src_type != source:
                    continue
                if src_key[0] != ad_model:
                    continue
                data_sk = data.get('scenario_key', src_key[1])
                if data_sk != sk and not src_key[1].startswith(sk):
                    continue

                trajs = data['trajs']
                flag_id = TEACHER_FLAG_MAP[source]
                npc_w = data.get('npc_weight', 1.0)
                offset = data.get('segment_range', (0, None))[0]
                for t in range(len(trajs)):
                    frame_t = t + offset
                    labels[frame_t] = (trajs[t], flag_id, npc_w)

        key_ego_shield = (ad_model, sk, 'ego_shield_corrected')
        if key_ego_shield in self._replay_labels:
            data = self._replay_labels[key_ego_shield]
            trajs = data['trajs']
            npc_w = data.get('npc_weight', 1.0)
            flag_id = TEACHER_FLAG_MAP['ego_shield_corrected']
            for t in range(len(trajs)):
                labels[t] = (trajs[t], flag_id, npc_w)

        return labels

    def has_any_label(self, scenario, ad_model):
        """Check if any teacher label exists for this episode."""
        sk = derive_scenario_key(scenario)
        if (ad_model, sk, 'ego_shield_corrected') in self._replay_labels:
            return True
        for dk, data in self._disk_labels.items():
            src_type, src_key = dk
            if src_key[0] == ad_model:
                data_sk = data.get('scenario_key', src_key[1])
                if data_sk == sk or src_key[1].startswith(sk):
                    return True
        return False

    def get_stats(self):
        """Return teacher statistics for verification."""
        return dict(self._stats_detail)

    def save_manifest(self, output_dir=None):
        """Save teacher_pool/manifest.json and stats.json."""
        out = Path(output_dir) if output_dir else self.teacher_pool_dir
        out.mkdir(parents=True, exist_ok=True)

        stats = self.get_stats()
        total_frames = sum(s['frames'] for s in stats.values())
        total_episodes = sum(s['episodes'] for s in stats.values())

        manifest = {
            'ad_model': self.ad_model,
            'split': self.split,
            'total_frames': total_frames,
            'total_episodes': total_episodes,
            'sources': {},
            'idm_source_frames': self._idm_source_frames,
            'idm_source_ratio': self._idm_source_frames / max(total_frames, 1),
            'teacher_flag_map': TEACHER_FLAG_MAP,
        }
        for src, cnt in stats.items():
            manifest['sources'][src] = {
                'episodes': cnt['episodes'],
                'frames': cnt['frames'],
                'ratio': cnt['frames'] / max(total_frames, 1),
            }

        with open(out / 'manifest.json', 'w') as f:
            json.dump(manifest, f, indent=2)

        stats_out = {
            'per_source': stats,
            'total_frames': total_frames,
            'total_episodes': total_episodes,
            'idm_source_frames': self._idm_source_frames,
            'idm_source_ratio': self._idm_source_frames / max(total_frames, 1),
            'coverage_summary': {
                s: sorted(sources)
                for s, sources in self._coverage.items()
            },
        }
        with open(out / 'stats.json', 'w') as f:
            json.dump(stats_out, f, indent=2, default=str)

        log.info("Manifest and stats saved to %s", out)
        return manifest

    @property
    def coverage_summary(self):
        """Per-scene coverage summary."""
        return {s: sorted(sources)
                for s, sources in self._coverage.items()}
