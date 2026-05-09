#!/usr/bin/env python3
"""MOSAIC end-to-end pipeline: domain partition -> pilot runs -> scaling
law fitting -> mixture optimization -> mosaic_weights.pt output.

Usage:
    python scripts/mosaic/run_mosaic_pipeline.py \
        --cache_dir cache/ \
        --teacher_pool_dir teacher_pool/ \
        --output_dir results/mosaic/ \
        --budget_ratio 0.7 \
        --pilot_epochs 1

    # Quick test with fewer fractions and capped steps
    python scripts/mosaic/run_mosaic_pipeline.py \
        --cache_dir cache/ --teacher_pool_dir teacher_pool/ \
        --output_dir results/mosaic_smoke/ \
        --fractions 0.3 0.7 1.0 --max_steps_per_epoch 50

Output:
    results/mosaic/mosaic_weights.pt     -- consumed by finetune_A.py --use_mosaic
    results/mosaic/scaling_params.json   -- fitted scaling law parameters
    results/mosaic/domain_stats.json     -- domain partition statistics
    results/mosaic/pilot_results.json    -- raw pilot run metrics
    results/mosaic/allocation.json       -- per-domain frame allocation
    results/mosaic/optimization_log.json -- greedy iteration log
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'links'))

from posttrain.data.replay_dataset import HugsimReplayDataset
from posttrain.replay_sft_A.teacher_pool import TeacherPool
from posttrain.mosaic.domain_partitioner import (
    partition_domains, get_domain_statistics,
)
from posttrain.mosaic.pilot_runner import run_pilots
from posttrain.mosaic.scaling_law import fit_scaling_laws, save_scaling_params
from posttrain.mosaic.mixture_optimizer import optimize_mixture, save_allocation

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
)
log = logging.getLogger('mosaic_pipeline')


def parse_args():
    p = argparse.ArgumentParser(
        description='MOSAIC scaling-aware data selection pipeline')
    p.add_argument('--cache_dir', type=str,
                   default=str(PROJECT_ROOT / 'cache'))
    p.add_argument('--teacher_pool_dir', type=str,
                   default=str(PROJECT_ROOT / 'teacher_pool'))
    p.add_argument('--output_dir', type=str,
                   default=str(PROJECT_ROOT / 'results' / 'mosaic'))
    p.add_argument('--ad_model', type=str, default='uniad')
    p.add_argument('--ckpt_path', type=str, default='',
                   help='UniAD checkpoint for pilot run initialization')
    p.add_argument('--budget_ratio', type=float, default=0.7,
                   help='Fraction of total train frames to allocate')
    p.add_argument('--fractions', type=float, nargs='+',
                   default=[0.2, 0.4, 0.6, 0.8, 1.0],
                   help='Data fractions for pilot runs')
    p.add_argument('--pilot_epochs', type=int, default=1,
                   help='Training epochs per pilot run')
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--num_workers', type=int, default=2)
    p.add_argument('--min_domain_size', type=int, default=200)
    p.add_argument('--greedy_batch_size', type=int, default=100,
                   help='Frames added per greedy iteration')
    p.add_argument('--max_steps_per_epoch', type=int, default=0,
                   help='Cap steps per pilot epoch (0=unlimited)')
    p.add_argument('--skip_pilots', action='store_true',
                   help='Skip pilot runs, load existing pilot_results.json')
    p.add_argument('--device', type=str, default='cuda')
    return p.parse_args()


def _build_datasets(args):
    """Create train and val datasets with teacher pool."""
    log.info("Building train dataset...")
    train_pool = TeacherPool(
        cache_dir=args.cache_dir,
        teacher_pool_dir=args.teacher_pool_dir,
        ad_model=args.ad_model,
        split='train',
    )
    train_ds = HugsimReplayDataset(
        cache_dir=args.cache_dir,
        split='train',
        teacher_pool=train_pool,
        ad_model=args.ad_model,
    )
    log.info("Train: %d frames, %d episodes", len(train_ds),
             len(train_ds.episodes))

    log.info("Building val dataset...")
    val_pool = TeacherPool(
        cache_dir=args.cache_dir,
        teacher_pool_dir=args.teacher_pool_dir,
        ad_model=args.ad_model,
        split='val',
    )
    val_ds = HugsimReplayDataset(
        cache_dir=args.cache_dir,
        split='val',
        teacher_pool=val_pool,
        ad_model=args.ad_model,
    )
    log.info("Val: %d frames, %d episodes", len(val_ds),
             len(val_ds.episodes))

    return train_ds, val_ds


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    max_steps = args.max_steps_per_epoch if args.max_steps_per_epoch > 0 else None

    # ---- Step 0: Build datasets ----
    train_ds, val_ds = _build_datasets(args)

    if len(train_ds) == 0:
        log.error("Empty train dataset. Run Phase 2 teacher extraction first.")
        return

    # ---- Step 1: Domain partitioning ----
    log.info("=" * 60)
    log.info("MOSAIC Step 1: Domain Partitioning")
    log.info("=" * 60)

    domains, domain_meta = partition_domains(
        train_ds, min_domain_size=args.min_domain_size)

    domain_stats = get_domain_statistics(train_ds, domains, domain_meta)
    stats_path = os.path.join(args.output_dir, 'domain_stats.json')
    with open(stats_path, 'w') as f:
        json.dump(domain_stats, f, indent=2)
    log.info("Domain stats saved to %s", stats_path)

    # ---- Step 2: Pilot runs ----
    log.info("=" * 60)
    log.info("MOSAIC Step 2: Pilot Runs")
    log.info("=" * 60)

    pilot_results_path = os.path.join(args.output_dir, 'pilot_results.json')

    if args.skip_pilots and os.path.exists(pilot_results_path):
        log.info("Loading existing pilot results from %s", pilot_results_path)
        with open(pilot_results_path) as f:
            pilot_results = json.load(f)
    else:
        pilot_results = run_pilots(
            domains=domains,
            train_dataset=train_ds,
            val_dataset=val_ds,
            fractions=args.fractions,
            pilot_epochs=args.pilot_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            ckpt_path=args.ckpt_path,
            device=args.device,
            output_dir=args.output_dir,
            num_workers=args.num_workers,
            max_steps_per_epoch=max_steps,
        )

    # ---- Step 3: Scaling law fitting ----
    log.info("=" * 60)
    log.info("MOSAIC Step 3: Scaling Law Fitting")
    log.info("=" * 60)

    scaling_params = fit_scaling_laws(pilot_results)
    scaling_path = os.path.join(args.output_dir, 'scaling_params.json')
    save_scaling_params(scaling_params, scaling_path)

    # ---- Step 4: Mixture optimization ----
    log.info("=" * 60)
    log.info("MOSAIC Step 4: Mixture Optimization")
    log.info("=" * 60)

    domain_sizes = {did: len(indices) for did, indices in domains.items()}
    allocation, opt_log = optimize_mixture(
        scaling_params=scaling_params,
        domain_sizes=domain_sizes,
        budget_ratio=args.budget_ratio,
        batch_size=args.greedy_batch_size,
    )
    save_allocation(allocation, opt_log, args.output_dir)

    # ---- Step 5: Save mosaic_weights.pt ----
    log.info("=" * 60)
    log.info("MOSAIC Step 5: Saving weights")
    log.info("=" * 60)

    weights_data = {
        'allocation': allocation,
        'domains': domains,
        'domain_meta': domain_meta,
        'budget_ratio': args.budget_ratio,
        'scaling_params_path': scaling_path,
        'total_train_frames': len(train_ds),
    }

    weights_path = os.path.join(args.output_dir, 'mosaic_weights.pt')
    torch.save(weights_data, weights_path)
    log.info("MOSAIC weights saved to %s", weights_path)

    # ---- Summary ----
    total_selected = sum(allocation.values())
    total_available = sum(domain_sizes.values())
    log.info("=" * 60)
    log.info("MOSAIC Pipeline Complete")
    log.info("  Total frames: %d / %d (%.1f%%)",
             total_selected, total_available,
             100 * total_selected / max(total_available, 1))
    log.info("  Domains: %d", len(domains))
    log.info("  Output: %s", weights_path)
    log.info("")
    log.info("Next step:")
    log.info("  torchrun --nproc_per_node=4 scripts/phase2/finetune_A.py \\")
    log.info("      --use_mosaic --mosaic_weights %s \\", weights_path)
    log.info("      --output_dir results/phase2_mosaic/")
    log.info("=" * 60)


if __name__ == '__main__':
    main()
