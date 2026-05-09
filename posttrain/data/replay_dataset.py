"""HugsimReplayDataset — reads structured .pt caches for Phase 1+ training.

Loads episodes from cache/frames/{ad_model}/*.pt, filters by split and audit,
and builds a flat frame-level index. Only frames with valid labels (via
SafeLabelSelector or TeacherPool) are included.

Phase 1: uses SafeLabelSelector (cache-only labels)
Phase 2: uses TeacherPool (ego-centric teacher hierarchy + cache fallback)
"""

import json
import logging
import math
from collections import namedtuple
from functools import lru_cache
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

log = logging.getLogger(__name__)

FrameEntry = namedtuple('FrameEntry', [
    'ep_idx',
    'frame_idx',
    'source',
    'label_weight',
    'sample_weight',
    'adv_level',
    'scenario_key',
])


def compute_sample_weight(per_step_metrics, collision_step, frame_idx, w_max=8.0):
    """w_t = min(exp(-pdms/0.3) + 5*I[collision within 2 steps] + 3*I[dac==0], 8.0)"""
    pdms = per_step_metrics[4].item()
    dac = per_step_metrics[1].item()

    w = math.exp(-pdms / 0.3)
    if collision_step >= 0 and 0 < (collision_step - frame_idx) <= 2:
        w += 5.0
    if dac == 0:
        w += 3.0
    return min(w, w_max)


TEACHER_FLAG_NAMES = {
    0: 'adversarial_survival',
    1: 'cross_model_best',
    2: 'ego_shield_corrected',
    3: 'pre_collision_best',
    4: 'disk_recover_success',
    5: 'adaptive_cross_model',
    6: 'none',
}


class HugsimReplayDataset(Dataset):
    """Frame-level dataset for HUGSIM post-training.

    Args:
        cache_dir: path to cache/ directory
        split: 'train', 'val', or 'test'
        label_selector: SafeLabelSelector instance (Phase 1 mode, deprecated backward-compat only)
        teacher_pool: TeacherPool instance (Phase 2 mode, takes priority)
        ad_model: AD model filter (default 'uniad')
        meta_index_path: override path to meta_index.parquet
    """

    def __init__(self, cache_dir, split, label_selector=None,
                 teacher_pool=None, ad_model='uniad',
                 meta_index_path=None):
        self.cache_dir = Path(cache_dir)
        self.split = split
        self.label_selector = label_selector
        self.teacher_pool = teacher_pool
        self.ad_model = ad_model

        if teacher_pool is None and label_selector is None:
            raise ValueError("Must provide either label_selector or teacher_pool")

        mi_path = meta_index_path or (self.cache_dir / 'meta_index.parquet')
        self.meta = pd.read_parquet(mi_path)

        self.episodes = self.meta[
            (self.meta['split'] == split) &
            (self.meta['ad_model'] == ad_model)
        ].reset_index(drop=True)

        self._label_policy = self._load_label_policy()
        self._build_frame_index()

        source_counts = {}
        adv_counts = {}
        for fe in self.frames:
            source_counts[fe.source] = source_counts.get(fe.source, 0) + 1
            adv_counts[fe.adv_level] = adv_counts.get(fe.adv_level, 0) + 1
        log.info("HugsimReplayDataset[%s/%s]: %d episodes, %d frames | "
                 "sources=%s | adv_level=%s",
                 split, ad_model, len(self.episodes), len(self.frames),
                 source_counts, adv_counts)
        self._source_counts = source_counts
        self._adv_counts = adv_counts

    def _load_label_policy(self):
        """Load label_recovery_policy.json if available."""
        policy_path = self.cache_dir.parent / 'audit' / 'label_recovery_policy.json'
        if not policy_path.exists():
            policy_path = self.cache_dir / '..' / 'audit' / 'label_recovery_policy.json'
        if policy_path.exists():
            with open(policy_path) as f:
                return json.load(f)
        return {'mode': 'disk_recover'}

    def _build_frame_index(self):
        """Expand episodes into (episode_idx, frame_idx) tuples with labels."""
        self.frames: list[FrameEntry] = []

        for ep_idx in range(len(self.episodes)):
            row = self.episodes.iloc[ep_idx]
            cache_path = row['cache_path']
            scenario = row['scenario']
            adv_level = row.get('adv_level', 'unknown')

            from posttrain.replay_sft_A.teacher_pool import derive_scenario_key
            sk = derive_scenario_key(scenario)

            cache = self._load_cache(cache_path)
            n_frames = cache['command'].shape[0]
            collision_step = cache.get('collision_step', -1)
            if isinstance(collision_step, torch.Tensor):
                collision_step = collision_step.item()

            teacher_labels = None
            if self.teacher_pool is not None:
                teacher_labels = self.teacher_pool.get_labels_for_episode(
                    scenario, self.ad_model)

            for t in range(n_frames):
                label_traj = None
                source = None
                label_w = 1.0

                if teacher_labels and t in teacher_labels:
                    traj, flag_id, npc_w = teacher_labels[t]
                    label_traj = traj
                    source = TEACHER_FLAG_NAMES.get(flag_id, f'flag_{flag_id}')
                    label_w = npc_w

                elif self.label_selector is not None:
                    # deprecated backward-compat only: Phase 1 label_selector fallback
                    scene_id = row['scene_id']
                    is_success = row['termination_reason'] == 'route_complete'
                    result = self.label_selector.get_label(
                        cache, t, scene_id, is_success)
                    if result is not None:
                        label_traj, source, label_w = result

                if label_traj is None:
                    continue

                sw = compute_sample_weight(
                    cache['per_step_metrics'][t], collision_step, t)

                self.frames.append(FrameEntry(
                    ep_idx=ep_idx,
                    frame_idx=t,
                    source=source,
                    label_weight=label_w,
                    sample_weight=sw,
                    adv_level=adv_level,
                    scenario_key=sk,
                ))

    @lru_cache(maxsize=128)
    def _load_cache(self, cache_path: str) -> dict:
        full = self.cache_dir / cache_path
        return torch.load(full, map_location='cpu', weights_only=False)

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, idx):
        fe = self.frames[idx]
        row = self.episodes.iloc[fe.ep_idx]
        cache = self._load_cache(row['cache_path'])

        t = fe.frame_idx
        n_frames = cache['command'].shape[0]

        label_traj = self._get_label_traj(fe, cache, row)

        next_t = min(t + 1, n_frames - 1)
        actual_ctrl = cache['ego_state'][next_t, 8:10].float()

        combined_weight = fe.label_weight * fe.sample_weight

        collision_step = cache.get('collision_step', -1)
        if isinstance(collision_step, torch.Tensor):
            collision_step = collision_step.item()

        teacher_flag_id = cache.get('teacher_quality_flag', None)
        if teacher_flag_id is not None and t < teacher_flag_id.shape[0]:
            tqf = teacher_flag_id[t].item()
        else:
            tqf = 6  # 'none'

        return {
            'can_bus': cache['can_bus'][t].float(),
            'command': cache['command'][t].long(),
            'ego_state': cache['ego_state'][t].float(),
            'label_traj': label_traj,
            'weight': torch.tensor(combined_weight, dtype=torch.float32),
            'source': fe.source,
            'per_step_metrics': cache['per_step_metrics'][t].float(),
            'collision_step': collision_step,
            'actual_ctrl': actual_ctrl,
            'teacher_quality_flag': tqf,
            'adv_level': fe.adv_level,
            'scenario_key': fe.scenario_key,
        }

    def _get_label_traj(self, fe, cache, row):
        """Resolve label trajectory from teacher_pool or cache."""
        t = fe.frame_idx

        if self.teacher_pool is not None:
            teacher_labels = self.teacher_pool.get_labels_for_episode(
                row['scenario'], self.ad_model)
            if teacher_labels and t in teacher_labels:
                traj, _flag_id, _npc_w = teacher_labels[t]
                if isinstance(traj, torch.Tensor):
                    return traj.float()
                return torch.tensor(traj, dtype=torch.float32)

        if fe.source in ('disk_recover', 'disk_recover_success'):
            lidar_traj = cache.get('planned_traj_lidar_6x2')
            if lidar_traj is not None and t < lidar_traj.shape[0]:
                return lidar_traj[t].float()

        if self.label_selector is not None:
            # deprecated backward-compat only: Phase 1 fallback
            scene_id = row['scene_id']
            is_success = row['termination_reason'] == 'route_complete'
            result = self.label_selector.get_label(cache, t, scene_id, is_success)
            if result is not None:
                traj = result[0]
                if isinstance(traj, torch.Tensor):
                    return traj.float()
                return torch.tensor(traj, dtype=torch.float32)

        return torch.zeros(6, 2, dtype=torch.float32)

    @property
    def source_distribution(self):
        return dict(self._source_counts)

    @property
    def adv_level_distribution(self):
        return dict(self._adv_counts)

    def get_dataset_summary(self):
        """Return JSON-serializable summary for logging."""
        total = len(self.frames)
        idm_count = self._adv_counts.get('idm', 0)
        return {
            'split': self.split,
            'ad_model': self.ad_model,
            'total_frames': total,
            'total_episodes': len(self.episodes),
            'source_distribution': self._source_counts,
            'adv_level_distribution': self._adv_counts,
            'idm_source_ratio': idm_count / max(total, 1),
            'label_policy_mode': self._label_policy.get('mode', 'unknown'),
        }
