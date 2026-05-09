"""MOSAIC Sampler: drop-in replacement for ReplaySFTSampler.

Produces a per-frame weights tensor (float64, length N) from MOSAIC
domain allocation results, compatible with DistributedWeightedSampler
and WeightedRandomSampler.

Interface contract (matches ReplaySFTSampler):
    .weights   -> Tensor[N, float64]
    .sampler   -> WeightedRandomSampler
    get_epoch_source_stats() -> dict
    get_weight_summary()     -> dict
"""

import logging
from collections import defaultdict

import torch
from torch.utils.data import WeightedRandomSampler

from posttrain.mosaic.domain_partitioner import SOURCE_GROUP, DEFAULT_SOURCE_GROUP

log = logging.getLogger(__name__)


class MOSAICSampler:
    """Weighted sampler using MOSAIC-optimized domain allocations.

    Loads pre-computed MOSAIC weights (domain allocation + domain
    partition) and converts them into per-frame sampling weights.

    Args:
        dataset: HugsimReplayDataset with populated .frames.
        mosaic_weights_path: path to mosaic_weights.pt produced by
            run_mosaic_pipeline.py.
        failure_oversample: multiplier for failure-adjacent frames
            (same semantics as ReplaySFTSampler).
    """

    def __init__(self, dataset, mosaic_weights_path,
                 failure_oversample=3.0):
        self.dataset = dataset
        self.failure_oversample = failure_oversample

        data = torch.load(mosaic_weights_path, map_location='cpu',
                          weights_only=False)
        self._allocation = data['allocation']
        self._domains = data['domains']

        self._source_counts = defaultdict(int)
        self._adv_level_counts = defaultdict(int)

        self._weights = self._compute_weights()
        self.sampler = WeightedRandomSampler(
            self._weights, num_samples=len(self._weights),
            replacement=True)

    def _compute_weights(self):
        n = len(self.dataset)
        weights = torch.zeros(n, dtype=torch.float64)

        frame_to_domain = {}
        domain_selected_count = {}

        for did, indices in self._domains.items():
            alloc_n = self._allocation.get(did, 0)
            selected_set = set(indices[:alloc_n])
            domain_selected_count[did] = alloc_n

            for idx in indices:
                frame_to_domain[idx] = did
                if idx in selected_set:
                    fe = self.dataset.frames[idx]
                    self._source_counts[fe.source] += 1
                    self._adv_level_counts[fe.adv_level] += 1

        total_allocated = sum(self._allocation.values())
        if total_allocated == 0:
            log.warning("MOSAIC allocation is empty, falling back to uniform")
            return torch.ones(n, dtype=torch.float64)

        for did, indices in self._domains.items():
            alloc_n = self._allocation.get(did, 0)
            if alloc_n == 0:
                continue

            domain_weight = alloc_n / total_allocated
            per_frame_w = domain_weight / alloc_n

            for idx in indices[:alloc_n]:
                weights[idx] = per_frame_w

        for i in range(n):
            if weights[i] == 0:
                continue

            fe = self.dataset.frames[i]
            row = self.dataset.episodes.iloc[fe.ep_idx]
            cache = self.dataset._load_cache(row['cache_path'])

            metrics = cache['per_step_metrics'][fe.frame_idx]
            collision_step = cache.get('collision_step', -1)
            if isinstance(collision_step, torch.Tensor):
                collision_step = collision_step.item()

            pdms = metrics[4].item()
            is_failure = pdms < 0.3
            if (collision_step >= 0 and
                    0 < (collision_step - fe.frame_idx) <= 4):
                is_failure = True

            if is_failure:
                weights[i] *= self.failure_oversample

        w_sum = weights.sum()
        if w_sum > 0:
            weights = weights * (n / w_sum)

        nonzero = (weights > 0).sum().item()
        log.info("MOSAIC weights: %d/%d frames active (%.1f%%), "
                 "allocation=%s",
                 nonzero, n, 100 * nonzero / max(n, 1),
                 dict(self._allocation))

        return weights

    def get_epoch_source_stats(self, sampled_indices=None):
        """Compute source distribution for logging."""
        counts = defaultdict(int)
        adv_counts = defaultdict(int)
        indices = (sampled_indices if sampled_indices is not None
                   else range(len(self.dataset)))

        for i in indices:
            if self._weights[i] > 0:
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
        stats['total_active'] = total
        stats['method'] = 'mosaic'

        return stats

    def get_weight_summary(self):
        """Return summary of sampling weights for sanity checking."""
        w = self._weights
        total = w.sum().item()
        nonzero_mask = w > 0
        summary = {
            'n_samples': len(w),
            'n_active': nonzero_mask.sum().item(),
            'active_ratio': nonzero_mask.float().mean().item(),
            'total_weight': total,
            'mean_weight': w.mean().item(),
            'mean_active_weight': (w[nonzero_mask].mean().item()
                                   if nonzero_mask.any() else 0),
            'max_weight': w.max().item(),
            'method': 'mosaic',
        }

        domain_weight = defaultdict(float)
        for did, indices in self._domains.items():
            alloc_n = self._allocation.get(did, 0)
            for idx in indices[:alloc_n]:
                domain_weight[did] += w[idx].item()
        for did, dw in sorted(domain_weight.items()):
            summary[f'{did}_weight%'] = round(100 * dw / max(total, 1e-8), 1)

        return summary

    @property
    def weights(self):
        return self._weights

    @property
    def source_counts(self):
        return dict(self._source_counts)
