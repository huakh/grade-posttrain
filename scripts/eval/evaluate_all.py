#!/usr/bin/env python
"""Phase 1 evaluation: offline trajectory prediction metrics on val/test split.

Computes ADE, FDE, and per-source breakdown for the Phase 1 planning model.

Usage:
    python scripts/eval/evaluate_all.py \
        --ckpt results/phase1_g_revised/checkpoint.pth \
        --split val \
        --output results/phase1_g_revised/eval_val.csv
"""

import argparse
import csv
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

from posttrain.baseline_G.label_selector import SafeLabelSelector
from posttrain.baseline_G.trainer import Phase1PlanningModel
from posttrain.data.replay_dataset import HugsimReplayDataset

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
)
log = logging.getLogger('phase1_eval')


def collate_fn(batch):
    out = {}
    for k in batch[0]:
        if k == 'source':
            out[k] = [b[k] for b in batch]
        elif k == 'collision_step':
            out[k] = torch.tensor([b[k] for b in batch], dtype=torch.long)
        else:
            out[k] = torch.stack([b[k] for b in batch])
    return out


def parse_args():
    p = argparse.ArgumentParser(description='Phase 1 evaluation')
    p.add_argument('--ckpt', type=str, required=True,
                   help='Path to Phase 1 checkpoint')
    p.add_argument('--cache_dir', type=str,
                   default=str(PROJECT_ROOT / 'cache'))
    p.add_argument('--split', type=str, default='val', choices=['val', 'test'])
    p.add_argument('--ad_model', type=str, default='uniad')
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--output', type=str, default='')
    return p.parse_args()


@torch.no_grad()
def evaluate(model, loader, device):
    """Run evaluation, return per-frame metrics."""
    model.eval()
    results = []

    for batch in loader:
        can_bus = batch['can_bus'].to(device)
        ego_state = batch['ego_state'].to(device)
        command = batch['command'].to(device)
        label_traj = batch['label_traj'].to(device)
        sources = batch['source']
        metrics = batch['per_step_metrics']

        pred_traj = model(can_bus, ego_state, command)

        # Per-sample L2 error
        diff = pred_traj - label_traj
        per_point_l2 = torch.sqrt((diff ** 2).sum(dim=-1))  # (B, 6)
        ade = per_point_l2.mean(dim=1)  # (B,)
        fde = per_point_l2[:, -1]  # (B,)

        for i in range(len(sources)):
            results.append({
                'source': sources[i],
                'ade': ade[i].item(),
                'fde': fde[i].item(),
                'pdms': metrics[i, 4].item(),
                'dac': metrics[i, 1].item(),
                'collision_step': batch['collision_step'][i].item(),
            })

    return results


def aggregate_results(results):
    """Compute summary statistics."""
    by_source = defaultdict(list)
    all_ade = []
    all_fde = []

    for r in results:
        all_ade.append(r['ade'])
        all_fde.append(r['fde'])
        by_source[r['source']].append(r)

    summary = {
        'total_frames': len(results),
        'ade_mean': sum(all_ade) / max(len(all_ade), 1),
        'fde_mean': sum(all_fde) / max(len(all_fde), 1),
    }

    for src, items in by_source.items():
        n = len(items)
        summary[f'{src}_count'] = n
        summary[f'{src}_ade'] = sum(r['ade'] for r in items) / max(n, 1)
        summary[f'{src}_fde'] = sum(r['fde'] for r in items) / max(n, 1)

    return summary


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load checkpoint
    ckpt = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    model = Phase1PlanningModel()
    model.load_state_dict(ckpt['model_state_dict'])
    model = model.to(device)
    log.info("Loaded checkpoint from %s (epoch=%d, step=%d)",
             args.ckpt, ckpt.get('epoch', -1), ckpt.get('global_step', -1))

    # Build dataset
    cache_dir = Path(args.cache_dir)
    audit_dir = PROJECT_ROOT / 'audit'

    selector = SafeLabelSelector(
        cache_dir=str(cache_dir),
        meta_index_path=str(cache_dir / 'meta_index.parquet'),
        label_policy_path=str(audit_dir / 'label_recovery_policy.json'),
        ad_model=args.ad_model,
    )
    eval_ds = HugsimReplayDataset(
        cache_dir=str(cache_dir),
        split=args.split,
        label_selector=selector,
        ad_model=args.ad_model,
    )
    log.info("Eval dataset[%s]: %d frames from %d episodes",
             args.split, len(eval_ds), len(eval_ds.episodes))

    loader = DataLoader(
        eval_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    # Evaluate
    results = evaluate(model, loader, device)
    summary = aggregate_results(results)

    log.info("=== Evaluation Summary (%s) ===", args.split)
    for k, v in summary.items():
        if isinstance(v, float):
            log.info("  %s: %.4f", k, v)
        else:
            log.info("  %s: %s", k, v)

    # Save per-frame CSV
    output_path = args.output
    if not output_path:
        output_path = os.path.join(
            os.path.dirname(args.ckpt), f'eval_{args.split}.csv')
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    log.info("Per-frame results saved: %s", output_path)

    # Save summary JSON
    summary_path = output_path.replace('.csv', '_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    log.info("Summary saved: %s", summary_path)


if __name__ == '__main__':
    main()
