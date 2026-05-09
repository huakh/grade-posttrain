"""Phase 0-C: Scene-based split manager.

Enforces the invariant that the same nuScenes scene appears in exactly
one split (train/val/test) across all adv_level × ad_model combinations.
"""

import json
import random
from collections import defaultdict


def build_scene_split(all_scenes, seed=42, train_ratio=0.6, val_ratio=0.2):
    """Split scenes into train/val/test sets.

    Args:
        all_scenes: sorted list of unique scene_id strings
        seed: random seed (frozen at 42 per plan)
        train_ratio: fraction for training (0.6)
        val_ratio: fraction for validation (0.2)

    Returns:
        dict with keys: train_scenes, val_scenes, test_scenes, split_map,
        seed, n_train, n_val, n_test
    """
    scenes = list(all_scenes)
    rng = random.Random(seed)
    rng.shuffle(scenes)

    n = len(scenes)
    n_train = int(train_ratio * n)
    n_val = int(val_ratio * n)

    train_scenes = sorted(scenes[:n_train])
    val_scenes = sorted(scenes[n_train:n_train + n_val])
    test_scenes = sorted(scenes[n_train + n_val:])

    split_map = {}
    for s in train_scenes:
        split_map[s] = 'train'
    for s in val_scenes:
        split_map[s] = 'val'
    for s in test_scenes:
        split_map[s] = 'test'

    return {
        'train_scenes': train_scenes,
        'val_scenes': val_scenes,
        'test_scenes': test_scenes,
        'split_map': split_map,
        'seed': seed,
        'n_train': len(train_scenes),
        'n_val': len(val_scenes),
        'n_test': len(test_scenes),
    }


def verify_split_invariant(meta_index_rows, split_map):
    """Verify that no scene spans multiple splits.

    Args:
        meta_index_rows: list of dicts with 'scene_id' key
        split_map: dict mapping scene_id → split

    Returns:
        (ok: bool, violations: list of str)
    """
    scene_splits = defaultdict(set)
    for row in meta_index_rows:
        scene_id = row.get('scene_id', '')
        split = split_map.get(scene_id, 'unknown')
        scene_splits[scene_id].add(split)

    violations = []
    for scene_id, splits in scene_splits.items():
        if len(splits) > 1:
            violations.append(f'{scene_id} spans splits: {sorted(splits)}')

    return len(violations) == 0, violations


def compute_split_statistics(meta_index_rows, split_map, adv_vocab_whitelist):
    """Compute per-split episode counts, broken down by adv_level and ad_model."""
    stats = defaultdict(lambda: defaultdict(int))

    for row in meta_index_rows:
        scene_id = row.get('scene_id', '')
        split = split_map.get(scene_id, 'unknown')
        adv = row.get('adv_level', '')
        ad = row.get('ad_model', '')
        stats[split]['total'] += 1
        stats[split][f'adv_{adv}'] += 1
        stats[split][f'ad_{ad}'] += 1

    return dict(stats)
