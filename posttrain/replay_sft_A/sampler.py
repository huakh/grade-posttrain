"""Phase 2: Weighted sampler with NPC difficulty and teacher source weighting.

Key constraints (v2.5 errata-synced):
    - Failed frame oversampling: 3x weight
    - NPC difficulty weighting: attack=1.5, standard=1.2, mild=0.8, idm=0.3
    - Teacher source weighting: adversarial_survival > cross_model_best > ...
    - NPC=IDM teacher cap: <= 20% total weight
    - Adaptive samples: weight ceiling <= 15%
    - Per-epoch source distribution logging

See plans/ego_npc_audit_errata.md for the full ego/NPC audit.
"""

import logging
import math
from collections import defaultdict

import torch
import torch.distributed as dist
from torch.utils.data import Sampler, WeightedRandomSampler

log = logging.getLogger(__name__)

NPC_DIFFICULTY_WEIGHT = {
    'attack': 1.5,
    'standard': 1.2,
    'mild': 0.8,
    'idm': 0.3,
}

TEACHER_SOURCE_WEIGHT = {
    'adversarial_survival': 1.5,
    'cross_model_best': 1.3,
    'ego_shield_corrected': 1.0,
    'pre_collision_best': 0.8,
    'disk_recover_success': 0.5,
    'adaptive_cross_model': 0.7,
    'none': 0.0,
}


class ReplaySFTSampler:
    """Weighted sampler for Phase 2 Replay-SFT training.

    Produces a WeightedRandomSampler that weights samples by:
    1. Failure proximity (3x for near-collision frames)
    2. NPC adversarial difficulty (higher weight for harder NPC conditions)
    3. Teacher source quality (higher weight for better teacher types)

    Args:
        dataset: HugsimReplayDataset with teacher_pool-aware frames
        failure_oversample: weight multiplier for failure frames
        idm_weight_cap: maximum proportion of NPC=IDM samples (0.2 = 20%)
        adaptive_weight_ceil: maximum proportion of adaptive samples
    """

    def __init__(self, dataset, failure_oversample=3.0,
                 idm_weight_cap=0.2, adaptive_weight_ceil=0.15):
        self.dataset = dataset
        self.failure_oversample = failure_oversample
        self.idm_weight_cap = idm_weight_cap
        self.adaptive_weight_ceil = adaptive_weight_ceil

        self._source_counts = defaultdict(int)
        self._adv_level_counts = defaultdict(int)
        self._weights = self._compute_weights()
        self.sampler = WeightedRandomSampler(
            self._weights, num_samples=len(self._weights),
            replacement=True)

    def _compute_weights(self):
        """Compute per-sample weights with source and difficulty weighting."""
        n = len(self.dataset)
        weights = torch.ones(n, dtype=torch.float64)

        source_indices = defaultdict(list)
        idm_indices = []

        for i in range(n):
            fe = self.dataset.frames[i]
            source = fe.source
            adv_level = fe.adv_level
            self._source_counts[source] += 1
            self._adv_level_counts[adv_level] += 1
            source_indices[source].append(i)

            source_w = TEACHER_SOURCE_WEIGHT.get(source, 0.5)
            weights[i] *= source_w

            npc_w = NPC_DIFFICULTY_WEIGHT.get(adv_level, 1.0)
            weights[i] *= npc_w
            if adv_level == 'idm':
                idm_indices.append(i)

            ep_idx = fe.ep_idx
            row = self.dataset.episodes.iloc[ep_idx]
            cache = self.dataset._load_cache(row['cache_path'])

            metrics = cache['per_step_metrics'][fe.frame_idx]
            collision_step = cache.get('collision_step', -1)
            if isinstance(collision_step, torch.Tensor):
                collision_step = collision_step.item()

            pdms = metrics[4].item()
            is_failure = pdms < 0.3
            if collision_step >= 0 and 0 < (collision_step - fe.frame_idx) <= 4:
                is_failure = True

            if is_failure:
                weights[i] *= self.failure_oversample

        self._enforce_caps(weights, idm_indices, source_indices)

        return weights

    def _enforce_caps(self, weights, idm_indices, source_indices):
        """Enforce NPC=IDM cap and adaptive ceiling."""
        total_weight = weights.sum().item()

        if idm_indices:
            idm_weight = sum(weights[i].item() for i in idm_indices)
            idm_ratio = idm_weight / max(total_weight, 1e-8)
            if idm_ratio > self.idm_weight_cap and idm_weight > 0:
                target = self.idm_weight_cap * total_weight
                scale = target / idm_weight
                for i in idm_indices:
                    weights[i] *= scale
                log.info("NPC=IDM weight capped: %.1f%% -> %.1f%%",
                         100 * idm_ratio, 100 * self.idm_weight_cap)

        adaptive_sources = {'adaptive_cross_model'}
        adaptive_weight = sum(
            weights[i].item()
            for src in adaptive_sources
            for i in source_indices.get(src, []))
        total_weight = weights.sum().item()
        adaptive_ratio = adaptive_weight / max(total_weight, 1e-8)

        if adaptive_ratio > self.adaptive_weight_ceil and adaptive_weight > 0:
            target = self.adaptive_weight_ceil * total_weight
            scale = target / adaptive_weight
            for src in adaptive_sources:
                for i in source_indices.get(src, []):
                    weights[i] *= scale
            log.info("Adaptive weight capped: %.1f%% -> %.1f%%",
                     100 * adaptive_ratio, 100 * self.adaptive_weight_ceil)

    def get_epoch_source_stats(self, sampled_indices=None):
        """Compute source distribution for logging."""
        counts = defaultdict(int)
        adv_counts = defaultdict(int)
        indices = sampled_indices if sampled_indices is not None else range(
            len(self.dataset))

        for i in indices:
            fe = self.dataset.frames[i]
            counts[fe.source] += 1
            adv_counts[fe.adv_level] += 1

        total = sum(counts.values())
        stats = {}
        for source, count in sorted(counts.items()):
            pct = count / max(total, 1)
            stats[f'{source}%'] = round(pct * 100, 1)
            stats[f'{source}_count'] = count

        idm_count = adv_counts.get('idm', 0)
        stats['idm_adv_level%'] = round(100 * idm_count / max(total, 1), 1)

        adaptive_count = counts.get('adaptive_cross_model', 0)
        stats['adaptive%'] = round(100 * adaptive_count / max(total, 1), 1)

        warn_msgs = []
        if stats['idm_adv_level%'] > 25:
            warn_msgs.append(
                f"NPC=IDM frames = {stats['idm_adv_level%']:.1f}% (expected <= 20%)")
        if stats['adaptive%'] > 20:
            warn_msgs.append(
                f"Adaptive = {stats['adaptive%']:.1f}% (expected <= 15%)")
        for msg in warn_msgs:
            log.warning("Source distribution warning: %s", msg)

        return stats

    def get_weight_summary(self):
        """Return summary of sampling weights for sanity checking."""
        w = self._weights
        total = w.sum().item()
        summary = {
            'n_samples': len(w),
            'total_weight': total,
            'mean_weight': w.mean().item(),
            'max_weight': w.max().item(),
            'min_nonzero_weight': w[w > 0].min().item() if (w > 0).any() else 0,
            'zero_weight_count': (w == 0).sum().item(),
        }

        for source, indices in defaultdict(list,
                {fe.source: [] for fe in self.dataset.frames}).items():
            pass
        source_weight = defaultdict(float)
        for i, fe in enumerate(self.dataset.frames):
            source_weight[fe.source] += w[i].item()
        for src, sw in sorted(source_weight.items()):
            summary[f'{src}_weight%'] = round(100 * sw / max(total, 1e-8), 1)

        return summary

    @property
    def source_counts(self):
        return dict(self._source_counts)

    @property
    def weights(self):
        return self._weights


class DistributedWeightedSampler(Sampler):
    """DDP-compatible weighted sampler.

    Combines DistributedSampler's rank-based data partitioning with
    WeightedRandomSampler's per-sample weighting.  Each rank draws
    its own shard of indices via weighted multinomial sampling, using
    a different seed per rank+epoch so shards don't overlap in
    expectation.
    """

    def __init__(self, weights, num_replicas=None, rank=None,
                 shuffle=True, seed=0):
        if num_replicas is None:
            num_replicas = dist.get_world_size()
        if rank is None:
            rank = dist.get_rank()

        self.weights = torch.as_tensor(weights, dtype=torch.float64)
        self.num_replicas = num_replicas
        self.rank = rank
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

        self.total_size = len(self.weights)
        self.num_samples = math.ceil(self.total_size / self.num_replicas)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch * self.num_replicas + self.rank)
        indices = torch.multinomial(
            self.weights, self.num_samples, replacement=True,
            generator=g,
        ).tolist()
        return iter(indices)

    def __len__(self):
        return self.num_samples
