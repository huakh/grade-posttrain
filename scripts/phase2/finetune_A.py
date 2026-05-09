#!/usr/bin/env python3
"""Phase 2: Replay-SFT (A) — UniAD planning_head fine-tuning.

Fine-tunes UniAD's planning_head using teacher labels from teacher_pool/
(adversarial_survival, cross_model_best, ego_shield_corrected,
pre_collision_best, disk_recover_success). Backbone + perception are frozen.

BEV Strategy:
    Route A (smoke test): BEV surrogate — learned embedding from can_bus +
        ego_state. Sufficient for verifying training loop correctness.
    Route B (full train): Online BEV from frozen UniAD backbone (requires
        camera images or pre-cached BEV features).

Usage:
    # Smoke test (1-5 iterations)
    python scripts/phase2/finetune_A.py --smoke_test --max_steps 5

    # Full training
    torchrun --nproc_per_node=8 scripts/phase2/finetune_A.py \\
        --epochs 2 --batch_size 4

Known gaps:
    - bev_pooled=None in all caches → Route A (surrogate) used by default
    - Full UniAD planning_head with real BEV requires either:
      (a) Camera image caching + online backbone forward
      (b) Pre-computed BEV feature caching (~358GB for all episodes)
    - These gaps are documented, not silently worked around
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
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'links'))

from posttrain.replay_sft_A.teacher_pool import TeacherPool
from posttrain.replay_sft_A.sampler import ReplaySFTSampler, DistributedWeightedSampler
from posttrain.data.replay_dataset import HugsimReplayDataset

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
)
log = logging.getLogger('finetune_A')

PLANNING_STEPS = 6
EMBED_DIMS = 256


class Phase2PlanningModel(nn.Module):
    """UniAD-compatible planning_head for Phase 2.

    Architecture matches UniAD's PlanningHeadSingleMode so that
    weights can be transferred from the pretrained checkpoint.

    BEV input handling:
        - If bev_feat is provided (Route B), use cross-attention
        - If bev_feat is None (Route A), use learned surrogate from
          can_bus + ego_state → provides a reasonable proxy for BEV
    """

    def __init__(self, embed_dims=EMBED_DIMS, planning_steps=PLANNING_STEPS,
                 n_heads=8, use_bev_surrogate=True):
        super().__init__()
        self.embed_dims = embed_dims
        self.planning_steps = planning_steps
        self.use_bev_surrogate = use_bev_surrogate

        self.bev_surrogate = nn.Sequential(
            nn.Linear(18 + 10, embed_dims),
            nn.LayerNorm(embed_dims),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dims, embed_dims),
            nn.LayerNorm(embed_dims),
            nn.ReLU(inplace=True),
        )

        self.ego_query = nn.Parameter(torch.randn(1, 1, embed_dims) * 0.02)

        self.cross_attn = nn.MultiheadAttention(
            embed_dims, n_heads, batch_first=True)

        self.navi_embed = nn.Embedding(3, embed_dims)

        self.fuser = nn.Sequential(
            nn.Linear(embed_dims * 2, embed_dims),
            nn.LayerNorm(embed_dims),
            nn.ReLU(inplace=True),
        )

        self.reg_branch = nn.Sequential(
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(),
            nn.Linear(embed_dims, planning_steps * 2),
        )

    def forward(self, can_bus, ego_state, command, bev_feat=None):
        """
        Args:
            can_bus:   (B, 18)
            ego_state: (B, 10)
            command:   (B,) LongTensor in {0, 1, 2}
            bev_feat:  (B, N, embed_dims) or None
        Returns:
            traj: (B, planning_steps, 2) cumulative trajectory
        """
        B = can_bus.shape[0]

        if bev_feat is None:
            sensor_input = torch.cat([can_bus, ego_state], dim=-1)
            bev_feat = self.bev_surrogate(sensor_input).unsqueeze(1)

        query = self.ego_query.expand(B, -1, -1)
        attended, _ = self.cross_attn(query, bev_feat, bev_feat)
        attended = attended.squeeze(1)

        navi = self.navi_embed(command.clamp(0, 2))
        fused = self.fuser(torch.cat([attended, navi], dim=-1))

        raw = self.reg_branch(fused)
        traj = raw.view(B, self.planning_steps, 2)
        traj = torch.cumsum(traj, dim=1)
        return traj

    def load_uniad_planning_weights(self, ckpt_path):
        """Transfer compatible weights from UniAD checkpoint."""
        try:
            state = torch.load(ckpt_path, map_location='cpu',
                               weights_only=False)
            if 'state_dict' in state:
                state = state['state_dict']

            prefixes = ['planning_head.', 'pts_bbox_head.planning_head.']
            loaded = []
            for our_name, our_param in self.named_parameters():
                for prefix in prefixes:
                    ckpt_key = prefix + our_name
                    if ckpt_key in state and state[ckpt_key].shape == our_param.shape:
                        our_param.data.copy_(state[ckpt_key])
                        loaded.append(our_name)
                        break

            log.info("UniAD weight transfer: %d/%d params: %s",
                     len(loaded), len(list(self.parameters())), loaded)
            return loaded
        except Exception as e:
            log.warning("Failed to load UniAD weights: %s", e)
            return []


def traj2control(traj, dt=0.5):
    """Approximate (accel, steer_rate) from trajectory."""
    if traj.shape[1] < 3:
        return torch.zeros(traj.shape[0], 2, device=traj.device,
                           dtype=traj.dtype)
    vel = (traj[:, 1:] - traj[:, :-1]) / dt
    accel = (vel[:, 1:] - vel[:, :-1]) / dt
    forward_accel = accel[:, 0, 0]
    forward_vel = vel[:, 0, 0].clamp(min=0.1)
    steer_rate = accel[:, 0, 1] / forward_vel
    return torch.stack([forward_accel, steer_rate], dim=-1)


class Phase2Criterion(nn.Module):
    """Phase 2 loss: trajectory + control aux + collision-aware.

    L = SmoothL1(pred_traj, label_traj) * weight
      + 0.3 * SmoothL1(pred_ctrl, label_ctrl)
      + 0.5 * collision_penalty
    """

    def __init__(self, ctrl_weight=0.3, col_weight=0.5):
        super().__init__()
        self.ctrl_weight = ctrl_weight
        self.col_weight = col_weight
        self.traj_loss = nn.SmoothL1Loss(reduction='none')
        self.ctrl_loss = nn.SmoothL1Loss()

    def forward(self, pred_traj, label_traj, weight, actual_ctrl,
                per_step_metrics=None, collision_step=None):
        per_sample_traj = self.traj_loss(
            pred_traj, label_traj).mean(dim=(1, 2))
        loss_traj = (per_sample_traj * weight).mean()

        pred_ctrl = traj2control(pred_traj)
        loss_ctrl = self.ctrl_loss(pred_ctrl, actual_ctrl)

        loss_col = torch.tensor(0.0, device=pred_traj.device)
        if per_step_metrics is not None:
            # nc (col 0): 1.0 = no collision, <1.0 = collision proximity
            nc = per_step_metrics[:, 0]
            nc_mask = nc < 1.0

            # collision_step: flag frames from episodes that ended in collision
            col_step_mask = torch.zeros(
                pred_traj.shape[0], dtype=torch.bool,
                device=pred_traj.device)
            if collision_step is not None:
                col_step_mask = collision_step >= 0

            col_mask = nc_mask | col_step_mask
            if col_mask.any():
                col_traj_err = self.traj_loss(
                    pred_traj[col_mask], label_traj[col_mask]).mean()
                loss_col = col_traj_err

        total = (loss_traj +
                 self.ctrl_weight * loss_ctrl +
                 self.col_weight * loss_col)

        return total, {
            'loss_total': total.item(),
            'loss_traj': loss_traj.item(),
            'loss_ctrl': loss_ctrl.item(),
            'loss_col': loss_col.item(),
            'col_mask_ratio': col_mask.float().mean().item()
                if per_step_metrics is not None and col_mask.any()
                else 0.0,
            'weight_mean': weight.mean().item(),
        }


_STRING_FIELDS = {'source', 'adv_level', 'scenario_key'}
_SCALAR_FIELDS = {'collision_step', 'teacher_quality_flag'}


def collate_fn(batch):
    """Custom collate handling string and scalar fields."""
    out = {}
    for k in batch[0]:
        if k in _STRING_FIELDS:
            out[k] = [b[k] for b in batch]
        elif k in _SCALAR_FIELDS:
            out[k] = torch.tensor([b[k] for b in batch], dtype=torch.long)
        else:
            out[k] = torch.stack([b[k] for b in batch])
    return out


def parse_args():
    p = argparse.ArgumentParser(description='Phase 2 Replay-SFT(A) Training')
    p.add_argument('--cache_dir', type=str,
                   default=str(PROJECT_ROOT / 'cache'))
    p.add_argument('--teacher_pool_dir', type=str,
                   default=str(PROJECT_ROOT / 'teacher_pool'))
    p.add_argument('--output_dir', type=str,
                   default=str(PROJECT_ROOT / 'results' / 'phase2_replay_sft'))
    p.add_argument('--ckpt_path', type=str, default='',
                   help='Path to UniAD pretrained checkpoint')
    p.add_argument('--ad_model', type=str, default='uniad')
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--weight_decay', type=float, default=0.01)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--log_interval', type=int, default=50)
    p.add_argument('--fp16', action='store_true', default=True)
    p.add_argument('--no_fp16', action='store_true')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--smoke_test', action='store_true',
                   help='Run minimal smoke test (few iterations)')
    p.add_argument('--max_steps', type=int, default=5,
                   help='Max steps for smoke test')
    p.add_argument('--phase1_fallback', action='store_true',
                   help='Also use Phase 1 label_selector as fallback')
    p.add_argument('--resume', type=str, default='',
                   help='Resume from checkpoint path (e.g. checkpoint_last.pth)')
    p.add_argument('--use_mosaic', action='store_true',
                   help='Use MOSAIC-optimized sampling weights')
    p.add_argument('--mosaic_weights', type=str, default='',
                   help='Path to mosaic_weights.pt from run_mosaic_pipeline.py')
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
    device = torch.device(f'cuda:{local_rank}'
                          if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed + rank)

    if is_main:
        os.makedirs(args.output_dir, exist_ok=True)

    # ---- Teacher pool ----
    teacher_pool = TeacherPool(
        cache_dir=args.cache_dir,
        teacher_pool_dir=args.teacher_pool_dir,
        ad_model=args.ad_model,
        split='train',
    )

    if is_main:
        teacher_stats = teacher_pool.get_stats()
        for src_type, counts in teacher_stats.items():
            log.info("Teacher [%s]: %d episodes, %d frames",
                     src_type, counts['episodes'], counts['frames'])

    # ---- Optional Phase 1 fallback ----
    label_selector = None
    if args.phase1_fallback:
        from posttrain.baseline_G.label_selector import SafeLabelSelector
        audit_dir = PROJECT_ROOT / 'audit'
        label_selector = SafeLabelSelector(
            cache_dir=args.cache_dir,
            meta_index_path=str(Path(args.cache_dir) / 'meta_index.parquet'),
            label_policy_path=str(audit_dir / 'label_recovery_policy.json'),
            ad_model=args.ad_model,
        )

    # ---- Dataset ----
    train_ds = HugsimReplayDataset(
        cache_dir=args.cache_dir,
        split='train',
        label_selector=label_selector,
        teacher_pool=teacher_pool,
        ad_model=args.ad_model,
    )

    if is_main:
        ds_summary = train_ds.get_dataset_summary()
        log.info("Train dataset: %d frames from %d episodes",
                 ds_summary['total_frames'], ds_summary['total_episodes'])
        log.info("Source distribution: %s", ds_summary['source_distribution'])
        log.info("Adv-level distribution: %s", ds_summary['adv_level_distribution'])
        log.info("IDM source ratio: %.1f%%", 100 * ds_summary['idm_source_ratio'])
        log.info("Label policy mode: %s", ds_summary['label_policy_mode'])

    if len(train_ds) == 0:
        log.error("Empty dataset — no teacher labels available. "
                  "Run replay_expert.py first or use --phase1_fallback")
        return

    # ---- Sampler (weighted in both single-GPU and DDP) ----
    try:
        if args.use_mosaic and args.mosaic_weights:
            from posttrain.mosaic.mosaic_sampler import MOSAICSampler
            mosaic_sampler = MOSAICSampler(train_ds, args.mosaic_weights)
            if is_main:
                log.info("MOSAIC sampler: %s",
                         mosaic_sampler.get_weight_summary())
                log.info("MOSAIC source stats: %s",
                         mosaic_sampler.get_epoch_source_stats())
            weights = mosaic_sampler.weights
        else:
            sft_sampler = ReplaySFTSampler(train_ds)
            if is_main:
                log.info("Source stats: %s",
                         sft_sampler.get_epoch_source_stats())
            weights = sft_sampler.weights

        if world_size > 1:
            sampler = DistributedWeightedSampler(
                weights,
                num_replicas=world_size, rank=rank, seed=args.seed)
        else:
            from torch.utils.data import WeightedRandomSampler
            sampler = WeightedRandomSampler(
                weights, num_samples=len(weights), replacement=True)
    except Exception as e:
        log.warning("Sampler creation failed (%s), using default", e)
        if world_size > 1:
            sampler = DistributedSampler(train_ds, num_replicas=world_size,
                                          rank=rank, shuffle=True)
        else:
            sampler = None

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

    # ---- Model ----
    model = Phase2PlanningModel(use_bev_surrogate=True)
    loaded_keys = []
    if args.ckpt_path and os.path.exists(args.ckpt_path):
        loaded_keys = model.load_uniad_planning_weights(args.ckpt_path)
        if is_main:
            log.info("UniAD weight transfer: %d params", len(loaded_keys))

    if is_main:
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log.info("Model params: %d (BEV surrogate mode)", n_params)
        log.info("NOTE: Using BEV surrogate (bev_pooled=None in cache). "
                 "Full UniAD planning_head with real BEV requires either "
                 "camera image caching or pre-computed BEV features.")

    model = model.to(device)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank])

    # ---- Optimizer + Scaler ----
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
            log.info("OLOR enabled: %d pretrained params, %d new params "
                     "(bev_surrogate etc.), max_rollback=%.4f, "
                     "min_rollback=%.4f, power=%.1f",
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
    criterion = Phase2Criterion(ctrl_weight=0.3, col_weight=0.5)

    start_epoch = 0
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        raw = model.module if isinstance(model, DDP) else model
        raw.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        start_epoch = ckpt.get('epoch', 0)
        if is_main:
            log.info("Resumed from %s (epoch %d, step %d)",
                     args.resume, start_epoch, ckpt.get('global_step', 0))

    # ---- Config + Dataset Summary ----
    ds_summary = train_ds.get_dataset_summary()
    teacher_stats = teacher_pool.get_stats()
    total_teacher_frames = sum(s['frames'] for s in teacher_stats.values())
    idm_teacher_frames = teacher_stats.get('disk_recover_success', {}).get('frames', 0)

    config = {
        'phase': 2,
        'ad_model': args.ad_model,
        'lr': args.lr,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'weight_decay': args.weight_decay,
        'fp16': args.fp16,
        'world_size': world_size,
        'train_frames': ds_summary['total_frames'],
        'train_episodes': ds_summary['total_episodes'],
        'source_distribution': ds_summary['source_distribution'],
        'adv_level_distribution': ds_summary['adv_level_distribution'],
        'idm_source_ratio': ds_summary['idm_source_ratio'],
        'teacher_pool_frames': total_teacher_frames,
        'teacher_pool_idm_frames': idm_teacher_frames,
        'bev_mode': 'surrogate',
        'smoke_test': args.smoke_test,
        'seed': args.seed,
        'use_olor': args.use_olor,
        'olor_max_rollback': args.olor_max_rollback if args.use_olor else None,
        'olor_min_rollback': args.olor_min_rollback if args.use_olor else None,
        'olor_power': args.olor_power if args.use_olor else None,
    }
    if is_main:
        with open(os.path.join(args.output_dir, 'train_config.json'), 'w') as f:
            json.dump(config, f, indent=2)
        with open(os.path.join(args.output_dir, 'dataset_summary.json'), 'w') as f:
            json.dump(ds_summary, f, indent=2)
        log.info("Dataset summary saved.")

    # ---- Training loop ----
    log_rows = []
    global_step = 0
    global_sources = {}

    for epoch in range(start_epoch, args.epochs):
        if hasattr(sampler, 'set_epoch'):
            sampler.set_epoch(epoch)
        model.train()
        epoch_loss = 0.0
        epoch_sources = {}
        t0 = time.time()

        for batch_idx, batch in enumerate(train_loader):
            if args.smoke_test and global_step >= args.max_steps:
                log.info("Smoke test: stopping after %d steps", global_step)
                break

            can_bus = batch['can_bus'].to(device)
            ego_state = batch['ego_state'].to(device)
            command = batch['command'].to(device)
            label_traj = batch['label_traj'].to(device)
            weight = batch['weight'].to(device)
            actual_ctrl = batch['actual_ctrl'].to(device)
            metrics = batch['per_step_metrics'].to(device)
            col_step = batch['collision_step'].to(device)

            for s in batch['source']:
                epoch_sources[s] = epoch_sources.get(s, 0) + 1
                global_sources[s] = global_sources.get(s, 0) + 1

            with torch.amp.autocast('cuda', enabled=args.fp16):
                pred_traj = model(can_bus, ego_state, command)
                loss, loss_dict = criterion(
                    pred_traj, label_traj, weight, actual_ctrl,
                    metrics, col_step)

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
                log.info(
                    "Epoch %d [%d/%d] loss=%.4f "
                    "(traj=%.4f ctrl=%.4f col=%.4f col_r=%.2f) w=%.2f %.1fs",
                    epoch, batch_idx + 1, len(train_loader),
                    avg_loss, loss_dict['loss_traj'],
                    loss_dict['loss_ctrl'], loss_dict['loss_col'],
                    loss_dict['col_mask_ratio'],
                    loss_dict['weight_mean'], elapsed)

            log_rows.append({
                'epoch': epoch,
                'step': global_step,
                **loss_dict,
            })

        if args.smoke_test and global_step >= args.max_steps:
            break

        if is_main:
            avg = epoch_loss / max(batch_idx + 1, 1)
            total_epoch = sum(epoch_sources.values())
            src_pcts = {k: f"{100*v/total_epoch:.1f}%"
                        for k, v in epoch_sources.items()}
            log.info("Epoch %d done. avg_loss=%.4f time=%.1fs sources=%s",
                     epoch, avg, time.time() - t0, src_pcts)

            raw_model = model.module if isinstance(model, DDP) else model
            epoch_ckpt = {
                'model_state_dict': raw_model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'config': config,
                'epoch': epoch + 1,
                'global_step': global_step,
            }
            ep_path = os.path.join(
                args.output_dir, f'checkpoint_epoch{epoch+1}.pth')
            torch.save(epoch_ckpt, ep_path)
            log.info("Epoch checkpoint saved: %s", ep_path)

    # ---- Save outputs ----
    if is_main:
        raw_model = model.module if isinstance(model, DDP) else model
        ckpt = {
            'model_state_dict': raw_model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'config': config,
            'epoch': epoch + 1,
            'global_step': global_step,
        }
        ckpt_path = os.path.join(args.output_dir, 'checkpoint_last.pth')
        torch.save(ckpt, ckpt_path)
        log.info("Checkpoint saved: %s", ckpt_path)

        if log_rows:
            log_path = os.path.join(args.output_dir, 'train_log.csv')
            with open(log_path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=log_rows[0].keys())
                writer.writeheader()
                writer.writerows(log_rows)
            log.info("Training log saved: %s", log_path)

        final_avg_loss = epoch_loss / max(batch_idx + 1, 1) if 'batch_idx' in dir() else 0
        total_sampled = max(sum(global_sources.values()), 1)
        train_stats = {
            'final_epoch': epoch + 1 if 'epoch' in dir() else 0,
            'global_step': global_step,
            'final_avg_loss': final_avg_loss,
            'total_trainable_frames': ds_summary['total_frames'],
            'teacher_source_frame_counts': ds_summary['source_distribution'],
            'sampled_source_distribution': global_sources,
            'sampled_source_pct': {
                k: round(100 * v / total_sampled, 2)
                for k, v in global_sources.items()
            },
            'idm_source_ratio': ds_summary['idm_source_ratio'],
            'adv_level_distribution': ds_summary['adv_level_distribution'],
            'teacher_pool_stats': {k: v for k, v in teacher_stats.items()},
        }
        with open(os.path.join(args.output_dir, 'train_stats.json'), 'w') as f:
            json.dump(train_stats, f, indent=2, default=str)
        log.info("Train stats saved.")

        log.info("Phase 2 finetune_A complete. Output: %s", args.output_dir)


if __name__ == '__main__':
    main()
