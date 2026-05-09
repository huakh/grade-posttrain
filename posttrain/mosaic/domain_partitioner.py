"""MOSAIC Step 1: Domain partitioning for scaling-aware data selection.

Partitions HugsimReplayDataset frames into discrete domains based on
(adv_level, teacher_source_group). Within each domain, frames are ranked
by sample_weight (descending) so that higher-importance frames are
selected first during budget-constrained mixture optimization.

Reference: MOSAIC (arXiv:2604.08366), Section 3.1
"""

import logging
from collections import defaultdict

log = logging.getLogger(__name__)

SOURCE_GROUP = {
    'adversarial_survival': 'high',
    'cross_model_best': 'high',
    'ego_shield_corrected': 'medium',
    'pre_collision_best': 'medium',
    'disk_recover_success': 'low',
    'adaptive_cross_model': 'low',
}

DEFAULT_SOURCE_GROUP = 'low'


def partition_domains(dataset, min_domain_size=200):
    """Partition dataset frames into MOSAIC domains.

    Each domain is identified by "{adv_level}_{source_group}".
    Domains smaller than min_domain_size are merged into the largest
    domain sharing the same adv_level.

    Args:
        dataset: HugsimReplayDataset with populated .frames list.
        min_domain_size: domains with fewer frames get merged.

    Returns:
        domains: dict mapping domain_id -> list of frame indices
                 (sorted by sample_weight descending).
        domain_meta: dict mapping domain_id -> metadata dict with keys
                     adv_level, source_group, n_frames.
    """
    raw_groups = defaultdict(list)

    for idx, fe in enumerate(dataset.frames):
        sg = SOURCE_GROUP.get(fe.source, DEFAULT_SOURCE_GROUP)
        key = f"{fe.adv_level}_{sg}"
        raw_groups[key].append((idx, fe.sample_weight))

    for key in raw_groups:
        raw_groups[key].sort(key=lambda x: x[1], reverse=True)

    adv_level_domains = defaultdict(list)
    for key in raw_groups:
        adv = key.rsplit('_', 1)[0]
        adv_level_domains[adv].append(key)

    domains = {}
    merged_into = {}

    for adv, keys in adv_level_domains.items():
        large = [(k, len(raw_groups[k])) for k in keys
                 if len(raw_groups[k]) >= min_domain_size]
        small = [k for k in keys if len(raw_groups[k]) < min_domain_size]

        if not large and small:
            combined_key = f"{adv}_mixed"
            combined = []
            for k in small:
                combined.extend(raw_groups[k])
                merged_into[k] = combined_key
            combined.sort(key=lambda x: x[1], reverse=True)
            domains[combined_key] = [idx for idx, _ in combined]
        else:
            for k, _ in large:
                domains[k] = [idx for idx, _ in raw_groups[k]]

            if small:
                target = max(large, key=lambda x: x[1])[0]
                for k in small:
                    merged_into[k] = target
                    extra = raw_groups[k]
                    existing = [(i, _get_weight(dataset, i))
                                for i in domains[target]]
                    existing.extend(extra)
                    existing.sort(key=lambda x: x[1], reverse=True)
                    domains[target] = [idx for idx, _ in existing]

    domain_meta = {}
    for did, indices in domains.items():
        parts = did.rsplit('_', 1)
        adv = parts[0] if len(parts) == 2 else did
        sg = parts[1] if len(parts) == 2 else 'mixed'
        domain_meta[did] = {
            'adv_level': adv,
            'source_group': sg,
            'n_frames': len(indices),
        }

    if merged_into:
        log.info("Domain merges (< %d frames): %s", min_domain_size,
                 {k: v for k, v in merged_into.items()})

    total = sum(len(v) for v in domains.values())
    log.info("Partitioned %d frames into %d domains: %s",
             total, len(domains),
             {k: v['n_frames'] for k, v in domain_meta.items()})

    return domains, domain_meta


def _get_weight(dataset, frame_idx):
    """Extract sample_weight for a frame by index."""
    return dataset.frames[frame_idx].sample_weight


def get_domain_statistics(dataset, domains, domain_meta):
    """Compute per-domain statistics for logging and diagnostics.

    Uses frame-level metadata from FrameEntry (no cache I/O required).
    Returns a dict of dicts, one per domain.
    """
    stats = {}
    for did, indices in domains.items():
        meta = domain_meta[did]
        source_counts = defaultdict(int)
        total_weight = 0.0
        max_weight = 0.0
        min_weight = float('inf')

        for idx in indices:
            fe = dataset.frames[idx]
            source_counts[fe.source] += 1
            total_weight += fe.sample_weight
            max_weight = max(max_weight, fe.sample_weight)
            min_weight = min(min_weight, fe.sample_weight)

        n = len(indices)
        stats[did] = {
            **meta,
            'source_distribution': dict(source_counts),
            'mean_sample_weight': total_weight / max(n, 1),
            'max_sample_weight': max_weight,
            'min_sample_weight': min_weight if n > 0 else 0,
        }

    return stats
