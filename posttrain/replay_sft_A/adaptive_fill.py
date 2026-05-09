"""Phase 2: Adaptive fill — coverage analysis and fill plan for teacher labels.

Risk bucket (4-bucket v1):
    0: low_risk     (0-1 NPC nearby, TTC >= 1.5s)
    1: medium_ego   (0-1 NPC nearby, TTC < 1.5s)
    2: medium_npc   (2+ NPC nearby, TTC >= 1.5s)
    3: high_risk    (2+ NPC nearby, TTC < 1.5s)

Fill priority (v2.5 errata-synced):
    1. adaptive_cross_model — cross-scene retrieval for best AD model
    2. pre_collision_best   — good segments before collision
    3. label_starved        — still insufficient after all sources

See plans/ego_npc_audit_errata.md for the full ego/NPC audit.
"""

import json
import logging
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch

from posttrain.replay_sft_A.teacher_pool import (
    TEACHER_FLAG_MAP, derive_scenario_key)

log = logging.getLogger(__name__)

RISK_BUCKET_NAMES = {
    0: 'low_risk',
    1: 'medium_ego',
    2: 'medium_npc',
    3: 'high_risk',
}

FILL_THRESHOLD = 3
COVERAGE_WEAK_THRESHOLD = 5


class AdaptiveFiller:
    """Analyze teacher label coverage and generate fill plans.

    Operates on (scenario_key, command, risk_bucket) keys for
    fine-grained coverage tracking.
    """

    def __init__(self, cache_dir, teacher_pool,
                 fill_threshold=FILL_THRESHOLD,
                 coverage_weak_threshold=COVERAGE_WEAK_THRESHOLD,
                 max_adaptive_ratio=0.15):
        self.cache_dir = Path(cache_dir)
        self.teacher_pool = teacher_pool
        self.fill_threshold = fill_threshold
        self.coverage_weak_threshold = coverage_weak_threshold
        self.max_adaptive_ratio = max_adaptive_ratio

        self.meta = pd.read_parquet(self.cache_dir / 'meta_index.parquet')

    def analyze_coverage(self, split='train', ad_model='uniad'):
        """Compute coverage: per (scenario_key, command, risk_bucket) key.

        Returns:
            coverage: dict of (scenario_key, command_int, risk_bucket_int) -> n_safe
            frame_stats: total frame count stats
        """
        train_eps = self.meta[
            (self.meta['split'] == split) &
            (self.meta['ad_model'] == ad_model)
        ]

        coverage = defaultdict(int)
        total_frames = 0
        labeled_frames = 0

        for _, row in train_eps.iterrows():
            scenario = row['scenario']
            sk = derive_scenario_key(scenario)
            cache_path = self.cache_dir / row['cache_path']
            if not cache_path.exists():
                continue

            cache = torch.load(cache_path, map_location='cpu',
                               weights_only=False)
            T = cache['command'].shape[0]

            episode_labels = self.teacher_pool.get_labels_for_episode(
                scenario, ad_model)

            for t in range(T):
                total_frames += 1
                cmd = cache['command'][t].item()
                rb = cache['risk_bucket'][t].item()
                key = (sk, cmd, rb)

                if t in episode_labels:
                    coverage[key] += 1
                    labeled_frames += 1

        frame_stats = {
            'total_frames': total_frames,
            'labeled_frames': labeled_frames,
            'label_rate': labeled_frames / max(total_frames, 1),
        }

        log.info("Coverage: %d keys, %d/%d frames labeled (%.1f%%)",
                 len(coverage), labeled_frames, total_frames,
                 100 * frame_stats['label_rate'])

        return dict(coverage), frame_stats

    def classify_keys(self, coverage):
        """Classify each key into sufficient / coverage_weak / needs_fill / label_starved.

        Returns:
            classification: dict of key -> category string
            summary: dict of category -> count
        """
        classification = {}
        summary = defaultdict(int)

        for key, n_safe in coverage.items():
            if n_safe >= self.coverage_weak_threshold:
                cat = 'sufficient'
            elif n_safe >= self.fill_threshold:
                cat = 'coverage_weak'
            elif n_safe > 0:
                cat = 'needs_fill'
            else:
                cat = 'label_starved'
            classification[key] = cat
            summary[cat] += 1

        log.info("Classification: %s", dict(summary))
        return classification, dict(summary)

    def get_fill_plan(self, coverage, classification):
        """Generate fill plan for needs_fill and label_starved keys.

        Fill priority:
            1. adaptive_cross_model: cross-scene retrieval for best AD model
            2. pre_collision_best: extract good segments before collision
            3. If still insufficient -> mark label_starved

        Returns list of fill actions.
        """
        fill_plan = []
        for key, cat in classification.items():
            if cat not in ('needs_fill', 'label_starved'):
                continue
            sk, cmd, bucket = key
            n_safe = coverage.get(key, 0)
            deficit = self.fill_threshold - n_safe

            actions = [
                {'type': 'adaptive_cross_model', 'command': int(cmd),
                 'risk_bucket': int(bucket),
                 'teacher_flag': TEACHER_FLAG_MAP['adaptive_cross_model']},
                {'type': 'pre_collision_best',
                 'scenario_key': sk,
                 'teacher_flag': TEACHER_FLAG_MAP['pre_collision_best']},
            ]

            fill_plan.append({
                'key': [sk, int(cmd), int(bucket)],
                'n_safe': n_safe,
                'deficit': deficit,
                'is_label_starved': n_safe == 0,
                'actions': actions,
            })

        log.info("Fill plan: %d keys need filling, total deficit = %d",
                 len(fill_plan),
                 sum(f['deficit'] for f in fill_plan))
        return fill_plan

    def generate_report(self, split='train', ad_model='uniad'):
        """Generate full coverage report.

        Returns a JSON-serializable dict.
        """
        coverage, frame_stats = self.analyze_coverage(split, ad_model)
        classification, summary = self.classify_keys(coverage)
        fill_plan = self.get_fill_plan(coverage, classification)

        per_bucket = defaultdict(lambda: defaultdict(int))
        for (sk, cmd, rb), cat in classification.items():
            bucket_name = RISK_BUCKET_NAMES.get(rb, f'bucket_{rb}')
            per_bucket[bucket_name][cat] += 1

        label_starved_keys = [
            f['key'] for f in fill_plan if f['is_label_starved']
        ]

        per_key_detail = {}
        for key, n_safe in coverage.items():
            sk, cmd, rb = key
            cat = classification.get(key, 'unknown')
            per_key_detail[f"{sk}|cmd{cmd}|rb{rb}"] = {
                'n_safe_original': n_safe,
                'category': cat,
            }

        report = {
            'frame_stats': frame_stats,
            'classification_summary': summary,
            'per_bucket_summary': {k: dict(v) for k, v in per_bucket.items()},
            'n_fill_keys': len(fill_plan),
            'total_deficit': sum(f['deficit'] for f in fill_plan),
            'n_label_starved': len(label_starved_keys),
            'label_starved_ratio': (len(label_starved_keys) /
                                     max(len(classification), 1)),
            'label_starved_keys': label_starved_keys[:20],
            'fill_plan': fill_plan[:50],
        }

        return report

    def save_report(self, report, output_path):
        """Save coverage report to JSON."""
        serializable = json.loads(json.dumps(report, default=str))
        with open(output_path, 'w') as f:
            json.dump(serializable, f, indent=2)
        log.info("Coverage report saved to %s", output_path)
