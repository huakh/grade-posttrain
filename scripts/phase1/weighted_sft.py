#!/usr/bin/env python
"""Phase 1: G-revised weighted SFT training entry.

Usage:
    # Single GPU
    python scripts/phase1/weighted_sft.py --ckpt_path PATH_TO_UNIAD_CKPT

    # Multi-GPU (DDP via torchrun)
    torchrun --nproc_per_node=4 scripts/phase1/weighted_sft.py --ckpt_path PATH

    # SLURM
    sbatch sbatch/phase1_train.sh
"""

import argparse
import csv
import json
import logging
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'links'))

from posttrain.baseline_G.label_selector import SafeLabelSelector
from posttrain.baseline_G.trainer import Phase1Criterion, Phase1PlanningModel
from posttrain.data.replay_dataset import HugsimReplayDataset

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
)
log = logging.getLogger('phase1_train')


def collate_fn(batch):
    """Custom collate that handles non-tensor fields from __getitem__."""
    out = {}
    for k in batch[0]:
        vals = [b[k] for b in batch]
        if isinstance(vals[0], torch.Tensor):
            out[k] = torch.stack(vals)
        elif isinstance(vals[0], (int, float)):
            dtype = torch.long if isinstance(vals[0], int) else torch.float32
            out[k] = torch.tensor(vals, dtype=dtype)
        else:
            out[k] = vals
    return out


def parse_args():
    p = argparse.ArgumentParser(description='Phase 1 G-revised training')
    p.add_argument('--cache_dir', type=str,
                   default=str(PROJECT_ROOT / 'cache'))
    p.add_argument('--output_dir', type=str,
                   default=str(PROJECT_ROOT / 'results' / 'phase1_g_revised'))
    p.add_argument('--ckpt_path', type=str, default='',
                   help='Path to UniAD pretrained checkpoint (optional)')
    p.add_argument('--ad_model', type=str, default='uniad')
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--weight_decay', type=float, default=0.01)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--log_interval', type=int, default=50)
    p.add_argument('--fp16', action='store_true', default=True)
    p.add_argument('--no_fp16', action='store_true')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--use_olor', action='store_true',
                   help='Enable OLOR weight rollback toward pretrained weights')
    p.add_argument('--olor_max_rollback', type=float, default=5e-3,
                   help='OLOR iota_1: max rollback level (shallow layers)')
    p.add_argument('--olor_min_rollback', type=float, default=0.0,
                   help='OLOR iota_2: min rollback level (deep layers)')
    p.add_argument('--olor_power', type=float, default=2.0,
                   help='OLOR gamma: layer-wise penalty decay power')
    return p.parse_args()


def setup_distributed():
    """Initialize DDP if launched via torchrun."""
    if 'RANK' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ['LOCAL_RANK'])
        dist.init_process_group('nccl')
        torch.cuda.set_device(local_rank)
        return rank, world_size, local_rank
    return 0, 1, 0


def main():
    args = parse_args()
    if args.no_fp16:
        args.fp16 = False

    rank, world_size, local_rank = setup_distributed()
    is_main = rank == 0
    device = torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')

    torch.manual_seed(args.seed + rank)

    if is_main:
        os.makedirs(args.output_dir, exist_ok=True)

    # ---- Validate Phase 0 outputs ----
    audit_dir = PROJECT_ROOT / 'audit'
    label_policy_path = audit_dir / 'label_recovery_policy.json'
    adv_vocab_path = audit_dir / 'adv_level_vocab.json'
    cache_dir = Path(args.cache_dir)
    split_manifest_path = cache_dir / 'split_manifest.json'
    meta_index_path = cache_dir / 'meta_index.parquet'

    for p in [label_policy_path, adv_vocab_path, split_manifest_path, meta_index_path]:
        assert p.exists(), f"Missing Phase 0 output: {p}"

    with open(adv_vocab_path) as f:
        adv_vocab = json.load(f)
    required_levels = {'attack', 'idm', 'mild', 'standard'}
    actual_levels = set(adv_vocab.get('whitelist', []))
    assert required_levels <= actual_levels, (
        f"adv_level whitelist missing: {required_levels - actual_levels}")

    if is_main:
        log.info("Phase 0 outputs validated. adv_levels=%s", sorted(actual_levels))

    # ---- Build dataset ----
    selector = SafeLabelSelector(
        cache_dir=str(cache_dir),
        meta_index_path=str(meta_index_path),
        label_policy_path=str(label_policy_path),
        ad_model=args.ad_model,
    )

    train_ds = HugsimReplayDataset(
        cache_dir=str(cache_dir),
        split='train',
        label_selector=selector,
        ad_model=args.ad_model,
        meta_index_path=str(meta_index_path),
    )

    if is_main:
        log.info("Train dataset: %d frames from %d episodes",
                 len(train_ds), len(train_ds.episodes))
        log.info("Source distribution: %s", train_ds.source_distribution)

    sampler = (DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True)
               if world_size > 1 else None)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=True,
    )

    # ---- Build model ----
    model = Phase1PlanningModel()
    loaded_keys = []
    if args.ckpt_path and os.path.exists(args.ckpt_path):
        loaded_keys = model.load_uniad_planning_weights(args.ckpt_path)
        if is_main:
            log.info("UniAD weight transfer: %d params loaded", len(loaded_keys))
    else:
        if is_main:
            log.info("No UniAD checkpoint provided, training from scratch")

    model = model.to(device)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank])

    # ---- Optimizer + scaler ----
    raw_model = model.module if isinstance(model, DDP) else model
    if args.use_olor and loaded_keys:
        from posttrain.optimizers import AdamWOLOR
        loaded_set = set(loaded_keys)
        pretrained_params = [p for n, p in raw_model.named_parameters()
                             if n in loaded_set]
        new_params = [p for n, p in raw_model.named_parameters()
                      if n not in loaded_set]
        param_groups = [
            {'params': pretrained_params, 'pretrained': True,
             'back_level_max': args.olor_max_rollback / args.lr,
             'back_level_min': args.olor_min_rollback,
             'back_pow': args.olor_power},
        ]
        if new_params:
            param_groups.append({'params': new_params, 'pretrained': False})
        optimizer = AdamWOLOR(param_groups, lr=args.lr,
                              weight_decay=args.weight_decay)
        if is_main:
            log.info("OLOR enabled: %d pretrained params, %d new params, "
                     "max_rollback=%.4f, min_rollback=%.4f, power=%.1f",
                     len(pretrained_params), len(new_params),
                     args.olor_max_rollback, args.olor_min_rollback,
                     args.olor_power)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                      weight_decay=args.weight_decay)
        if args.use_olor and not loaded_keys and is_main:
            log.warning("--use_olor specified but no pretrained keys loaded; "
                        "falling back to standard AdamW")
    scaler = torch.amp.GradScaler('cuda', enabled=args.fp16)
    criterion = Phase1Criterion(ctrl_weight=0.1)

    # ---- Save config ----
    config = {
        'ad_model': args.ad_model,
        'lr': args.lr,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'weight_decay': args.weight_decay,
        'fp16': args.fp16,
        'world_size': world_size,
        'train_frames': len(train_ds),
        'train_episodes': len(train_ds.episodes),
        'source_distribution': train_ds.source_distribution,
        'seed': args.seed,
        'use_olor': args.use_olor,
        'olor_max_rollback': args.olor_max_rollback if args.use_olor else None,
        'olor_min_rollback': args.olor_min_rollback if args.use_olor else None,
        'olor_power': args.olor_power if args.use_olor else None,
    }
    if is_main:
        with open(os.path.join(args.output_dir, 'train_config.json'), 'w') as f:
            json.dump(config, f, indent=2)

    # ---- Training loop ----
    log_rows = []
    global_step = 0

    for epoch in range(args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for batch_idx, batch in enumerate(train_loader):
            can_bus = batch['can_bus'].to(device)
            ego_state = batch['ego_state'].to(device)
            command = batch['command'].to(device)
            label_traj = batch['label_traj'].to(device)
            weight = batch['weight'].to(device)
            actual_ctrl = batch['actual_ctrl'].to(device)

            with torch.amp.autocast('cuda', enabled=args.fp16):
                pred_traj = model(can_bus, ego_state, command)
                loss, loss_dict = criterion(pred_traj, label_traj, weight, actual_ctrl)

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss_dict['loss_total']
            global_step += 1

            if is_main and (batch_idx + 1) % args.log_interval == 0:
                avg_loss = epoch_loss / (batch_idx + 1)
                elapsed = time.time() - t0
                log.info("Epoch %d [%d/%d] loss=%.4f (traj=%.4f ctrl=%.4f) "
                         "w=%.2f elapsed=%.1fs",
                         epoch, batch_idx + 1, len(train_loader),
                         avg_loss, loss_dict['loss_traj'], loss_dict['loss_ctrl'],
                         loss_dict['weight_mean'], elapsed)

            log_rows.append({
                'epoch': epoch,
                'step': global_step,
                'loss_total': loss_dict['loss_total'],
                'loss_traj': loss_dict['loss_traj'],
                'loss_ctrl': loss_dict['loss_ctrl'],
                'weight_mean': loss_dict['weight_mean'],
            })

        if is_main:
            avg = epoch_loss / max(len(train_loader), 1)
            log.info("Epoch %d done. avg_loss=%.4f, time=%.1fs",
                     epoch, avg, time.time() - t0)

    # ---- Save outputs ----
    if is_main:
        raw_model = model.module if isinstance(model, DDP) else model
        ckpt = {
            'model_state_dict': raw_model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'config': config,
            'epoch': args.epochs,
            'global_step': global_step,
        }
        ckpt_path = os.path.join(args.output_dir, 'checkpoint.pth')
        torch.save(ckpt, ckpt_path)
        log.info("Checkpoint saved: %s", ckpt_path)

        log_path = os.path.join(args.output_dir, 'train_log.csv')
        with open(log_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=log_rows[0].keys())
            writer.writeheader()
            writer.writerows(log_rows)
        log.info("Training log saved: %s", log_path)
        log.info("Phase 1 training complete. Output: %s", args.output_dir)


if __name__ == '__main__':
    main()
