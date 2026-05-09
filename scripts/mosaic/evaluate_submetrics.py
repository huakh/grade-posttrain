#!/usr/bin/env python3
"""Evaluate PDMS sub-metrics (nc, dac, ttc, c) on a val/test split.

Standalone script for computing per-sub-metric averages on the val set,
used independently of the MOSAIC pilot runner for quick diagnostics.

Usage:
    python scripts/mosaic/evaluate_submetrics.py \
        --ckpt results/phase2_replay_sft/checkpoint.pth \
        --split val \
        --output results/mosaic/submetrics_val.json
"""

import argparse
import json
import logging
import os
import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'links'))

from posttrain.data.replay_dataset import HugsimReplayDataset
from posttrain.replay_sft_A.teacher_pool import TeacherPool
from scripts.phase2.finetune_A import (
    Phase2PlanningModel, _STRING_FIELDS, _SCALAR_FIELDS,
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
)
log = logging.getLogger('submetrics_eval')

METRIC_NAMES = ['nc', 'dac', 'ttc', 'c', 'pdms']
METRIC_IDX = {'nc': 0, 'dac': 1, 'ttc': 2, 'c': 3, 'pdms': 4}


def collate_fn(batch):
    out = {}
    for k in batch[0]:
        if k in _STRING_FIELDS:
            out[k] = [b[k] for b in batch]
        elif k in _SCALAR_FIELDS:
            out[k] = torch.tensor([b[k] for b in batch], dtype=torch.long)
        else:
            out[k] = torch.stack([b[k] for b in batch])
    return out


@torch.no_grad()
def evaluate_submetrics(model, loader, device):
    """Compute per-sub-metric averages and breakdowns by adv_level."""
    model.eval()

    global_sums = {m: 0.0 for m in METRIC_NAMES}
    global_count = 0
    total_ade = 0.0

    by_adv = defaultdict(lambda: {'sums': {m: 0.0 for m in METRIC_NAMES},
                                  'count': 0})
    by_source = defaultdict(lambda: {'sums': {m: 0.0 for m in METRIC_NAMES},
                                     'count': 0})

    for batch in loader:
        can_bus = batch['can_bus'].to(device)
        ego_state = batch['ego_state'].to(device)
        command = batch['command'].to(device)
        label_traj = batch['label_traj'].to(device)
        metrics = batch['per_step_metrics']
        adv_levels = batch['adv_level']
        sources = batch['source']

        pred_traj = model(can_bus, ego_state, command)

        diff = pred_traj - label_traj
        per_point_l2 = torch.sqrt((diff ** 2).sum(dim=-1))
        ade = per_point_l2.mean(dim=1)
        total_ade += ade.sum().item()

        B = metrics.shape[0]
        global_count += B

        for m in METRIC_NAMES:
            vals = metrics[:, METRIC_IDX[m]]
            global_sums[m] += vals.sum().item()

            for i in range(B):
                v = vals[i].item()
                adv = adv_levels[i]
                src = sources[i]
                by_adv[adv]['sums'][m] += v
                by_adv[adv]['count'] = by_adv[adv].get('count', 0) + 1
                by_source[src]['sums'][m] += v
                by_source[src]['count'] = by_source[src].get('count', 0) + 1

    result = {
        'global': {
            'count': global_count,
            'ade': total_ade / max(global_count, 1),
        },
        'by_adv_level': {},
        'by_source': {},
    }
    for m in METRIC_NAMES:
        result['global'][m] = global_sums[m] / max(global_count, 1)

    for adv, data in by_adv.items():
        c = data['count']
        result['by_adv_level'][adv] = {
            'count': c,
            **{m: data['sums'][m] / max(c, 1) for m in METRIC_NAMES},
        }

    for src, data in by_source.items():
        c = data['count']
        result['by_source'][src] = {
            'count': c,
            **{m: data['sums'][m] / max(c, 1) for m in METRIC_NAMES},
        }

    return result


def parse_args():
    p = argparse.ArgumentParser(description='PDMS sub-metric evaluation')
    p.add_argument('--ckpt', type=str, default='',
                   help='Phase 2 checkpoint (empty = random init)')
    p.add_argument('--cache_dir', type=str,
                   default=str(PROJECT_ROOT / 'cache'))
    p.add_argument('--teacher_pool_dir', type=str,
                   default=str(PROJECT_ROOT / 'teacher_pool'))
    p.add_argument('--split', type=str, default='val',
                   choices=['val', 'test'])
    p.add_argument('--ad_model', type=str, default='uniad')
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--output', type=str, default='')
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = Phase2PlanningModel(use_bev_surrogate=True)
    if args.ckpt and os.path.exists(args.ckpt):
        ckpt = torch.load(args.ckpt, map_location='cpu', weights_only=False)
        state = ckpt.get('model_state_dict', ckpt)
        model.load_state_dict(state, strict=False)
        log.info("Loaded checkpoint from %s", args.ckpt)
    model = model.to(device)

    teacher_pool = TeacherPool(
        cache_dir=args.cache_dir,
        teacher_pool_dir=args.teacher_pool_dir,
        ad_model=args.ad_model,
        split=args.split,
    )

    eval_ds = HugsimReplayDataset(
        cache_dir=args.cache_dir,
        split=args.split,
        teacher_pool=teacher_pool,
        ad_model=args.ad_model,
    )
    log.info("Eval dataset[%s]: %d frames from %d episodes",
             args.split, len(eval_ds), len(eval_ds.episodes))

    loader = DataLoader(
        eval_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_fn,
        pin_memory=True,
    )

    result = evaluate_submetrics(model, loader, device)

    log.info("=== Sub-metric Evaluation (%s) ===", args.split)
    g = result['global']
    log.info("  ADE=%.4f  nc=%.4f  dac=%.4f  ttc=%.4f  c=%.4f  pdms=%.4f",
             g['ade'], g['nc'], g['dac'], g['ttc'], g['c'], g['pdms'])

    for adv, data in sorted(result['by_adv_level'].items()):
        log.info("  [%s] n=%d nc=%.4f dac=%.4f ttc=%.4f c=%.4f pdms=%.4f",
                 adv, data['count'], data['nc'], data['dac'],
                 data['ttc'], data['c'], data['pdms'])

    output_path = args.output
    if not output_path:
        output_path = str(PROJECT_ROOT / 'results' / 'mosaic' /
                          f'submetrics_{args.split}.json')
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(result, f, indent=2)
    log.info("Results saved to %s", output_path)


if __name__ == '__main__':
    main()
