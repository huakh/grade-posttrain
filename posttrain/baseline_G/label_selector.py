"""Phase 1: Safe label selector for G-revised baseline.

Core invariant: NEVER return a failed episode's own planned_traj as GT.

Source priority (high → low):
  1. shield_corrected   — shield-corrected trajectory from cache
  2. idm_replay         — trajectory from a successful IDM episode on the same scene
  3. disk_recover       — own planned_traj_lidar_6x2 (ONLY for successful episodes)
  4. hybrid             — IDM longitudinal + original lateral blend

Label policy mode (from label_recovery_policy.json) determines whether
disk_recover paths are trusted.

[Ego-NPC Audit Retrospective Note · 2026-04-21]
This module is PHASE 1 ONLY (completed, pipeline sanity check).
Known quality issues:
  - "idm_replay" actually means "ego trajectory when NPCs use IDM controller"
    (IDM describes NPC behavior, not ego). These are low-quality teachers because
    IDM-controlled NPCs rarely challenge the ego vehicle.
  - "shield_corrected" references the NPC-side GlobalSafetyShield, which never
    modifies ego trajectories. In practice shield_corrected_flag was always None
    in our cache so this path was never triggered.
  - Phase 1 checkpoints should NOT be used for Phase 2+ model initialization.
See plans/ego_npc_audit_errata.md for full audit.
"""

import json
import logging
from functools import lru_cache
from pathlib import Path

import pandas as pd
import torch

log = logging.getLogger(__name__)


class SafeLabelSelector:
    """Select safe training labels for each frame, respecting recovery policy."""

    def __init__(self, cache_dir, meta_index_path, label_policy_path, ad_model='uniad'):
        self.cache_dir = Path(cache_dir)
        self.meta = pd.read_parquet(meta_index_path)

        with open(label_policy_path) as f:
            self.policy = json.load(f)
        self.policy_mode = self.policy.get('mode', 'disk_recover')
        self.ad_model = ad_model
        self._build_idm_index()

        log.info("SafeLabelSelector: mode=%s, ad_model=%s, idm_index covers %d scenes",
                 self.policy_mode, self.ad_model, len(self.idm_index))

    def _build_idm_index(self):
        """Map scene_id → cache_path of successful IDM episodes (same ad_model)."""
        idm_success = self.meta[
            (self.meta['adv_level'] == 'idm') &
            (self.meta['termination_reason'] == 'route_complete') &
            (self.meta['ad_model'] == self.ad_model)
        ]
        self.idm_index: dict[str, list[str]] = {}
        for _, row in idm_success.iterrows():
            self.idm_index.setdefault(row['scene_id'], []).append(row['cache_path'])

    @lru_cache(maxsize=64)
    def _load_cache(self, cache_path: str) -> dict:
        full = self.cache_dir / cache_path
        return torch.load(full, map_location='cpu', weights_only=False)

    def _retrieve_idm_label(self, scene_id: str, frame_idx: int):
        """Get trajectory from the first suitable IDM replay episode."""
        for cpath in self.idm_index.get(scene_id, []):
            idm_cache = self._load_cache(cpath)
            traj = idm_cache.get('planned_traj_lidar_6x2')
            if traj is None:
                continue
            n = traj.shape[0]
            if frame_idx >= n:
                continue
            return traj[frame_idx]
        return None

    def get_label(self, episode_cache: dict, frame_idx: int,
                  scene_id: str, is_success: bool):
        """Return (label_traj_6x2, source_type, weight) or None.

        Args:
            episode_cache: loaded .pt cache dict for the episode
            frame_idx: frame index within the episode
            scene_id: scene identifier (e.g. 'scene-0001')
            is_success: whether this episode completed the route successfully
        """
        # --- Priority 1: Shield-corrected ---
        shield_flag = episode_cache.get('shield_corrected_flag')
        shield_traj = episode_cache.get('shield_corrected_traj_6x2')
        if (shield_flag is not None
                and frame_idx < len(shield_flag)
                and shield_flag[frame_idx].item()
                and shield_traj is not None
                and frame_idx < shield_traj.shape[0]):
            t = shield_traj[frame_idx]
            if t.shape == (6, 2):
                return t, 'shield_corrected', 1.0

        # --- Priority 2: IDM replay (for failed episodes, or always as enrichment) ---
        if not is_success and scene_id in self.idm_index:
            idm_traj = self._retrieve_idm_label(scene_id, frame_idx)
            if idm_traj is not None and idm_traj.shape == (6, 2):
                return idm_traj, 'idm_replay', 1.0

        # --- Priority 3: Disk-recovered own trajectory (ONLY for successful episodes) ---
        if is_success and self.policy_mode in ('disk_recover', 'down_weight'):
            traj = episode_cache.get('planned_traj_lidar_6x2')
            if traj is not None and frame_idx < traj.shape[0]:
                t = traj[frame_idx]
                if t.shape == (6, 2):
                    w = 0.7 if self.policy_mode == 'down_weight' else 1.0
                    return t, 'disk_recover', w

        # --- Priority 4: Hybrid (IDM longitudinal + original lateral) ---
        if not is_success and scene_id in self.idm_index:
            hybrid = self._compute_hybrid(episode_cache, frame_idx, scene_id)
            if hybrid is not None:
                return hybrid, 'hybrid', 0.8

        return None

    def _compute_hybrid(self, episode_cache, frame_idx, scene_id):
        """Blend IDM longitudinal with original planned lateral.

        Only used when the episode failed AND IDM replay exists but frame
        index exceeds the IDM episode length — we interpolate.
        """
        own_traj = episode_cache.get('planned_traj_lidar_6x2')
        if own_traj is None or frame_idx >= own_traj.shape[0]:
            return None

        idm_traj = self._retrieve_idm_label(scene_id, frame_idx)
        if idm_traj is None:
            # Try last available frame from IDM
            for cpath in self.idm_index.get(scene_id, []):
                idm_cache = self._load_cache(cpath)
                t = idm_cache.get('planned_traj_lidar_6x2')
                if t is not None and t.shape[0] > 0:
                    idm_traj = t[min(frame_idx, t.shape[0] - 1)]
                    break
        if idm_traj is None:
            return None

        own = own_traj[frame_idx].clone()
        # x = forward (longitudinal), y = lateral in ego/LiDAR frame
        own[:, 0] = idm_traj[:, 0]  # replace longitudinal with IDM
        return own
