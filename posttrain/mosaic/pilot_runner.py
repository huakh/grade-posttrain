"""MOSAIC Step 2: Automated pilot runs for fitting scaling laws.

For each domain at multiple data fractions, trains a fresh
Phase2PlanningModel for a short period and evaluates on the val set,
recording per-sub-metric (nc, dac, ttc, c) averages.

Reference: MOSAIC (arXiv:2604.08366), Section 3 — GetScalings
"""

import json
import logging
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, SubsetRandomSampler

log = logging.getLogger(__name__)

METRIC_NAMES = ['nc', 'dac', 'ttc', 'c']
METRIC_INDICES = {'nc': 0, 'dac': 1, 'ttc': 2, 'c': 3, 'pdms': 4}


def _build_model(ckpt_path='', device='cuda'):
    """Create a fresh Phase2PlanningModel on device."""
    # Lazy import to avoid circular dependency — finetune_A.py is a script,
    # not a package, so we import its classes after sys.path is set.
    from scripts.phase2.finetune_A import Phase2PlanningModel
    model = Phase2PlanningModel(use_bev_surrogate=True)
    if ckpt_path and os.path.exists(ckpt_path):
        model.load_uniad_planning_weights(ckpt_path)
    return model.to(device)


def _build_criterion():
    from scripts.phase2.finetune_A import Phase2Criterion
    return Phase2Criterion(ctrl_weight=0.3, col_weight=0.5)


def _collate_fn(batch):
    """Collate matching finetune_A.py's convention."""
    from scripts.phase2.finetune_A import _STRING_FIELDS, _SCALAR_FIELDS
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
def _evaluate_submetrics(model, val_loader, device):
    """Compute mean nc/dac/ttc/c on a val set after pilot training.

    Also computes trajectory ADE for sanity checking. Returns dict of
    metric_name -> float.
    """
    model.eval()
    sums = {m: 0.0 for m in METRIC_NAMES}
    sums['pdms'] = 0.0
    total_ade = 0.0
    count = 0

    for batch in val_loader:
        can_bus = batch['can_bus'].to(device)
        ego_state = batch['ego_state'].to(device)
        command = batch['command'].to(device)
        label_traj = batch['label_traj'].to(device)
        metrics = batch['per_step_metrics']

        pred_traj = model(can_bus, ego_state, command)

        diff = pred_traj - label_traj
        per_point_l2 = torch.sqrt((diff ** 2).sum(dim=-1))
        ade = per_point_l2.mean(dim=1)
        total_ade += ade.sum().item()

        B = metrics.shape[0]
        for m in METRIC_NAMES:
            sums[m] += metrics[:, METRIC_INDICES[m]].sum().item()
        sums['pdms'] += metrics[:, METRIC_INDICES['pdms']].sum().item()
        count += B

    if count == 0:
        return {m: 0.0 for m in METRIC_NAMES + ['pdms', 'ade']}

    result = {m: sums[m] / count for m in METRIC_NAMES}
    result['pdms'] = sums['pdms'] / count
    result['ade'] = total_ade / count
    return result


def _train_one_pilot(model, criterion, train_loader, optimizer, scaler,
                     device, max_steps=None):
    """Run one epoch of training, return mean loss."""
    model.train()
    total_loss = 0.0
    n_steps = 0

    for batch in train_loader:
        can_bus = batch['can_bus'].to(device)
        ego_state = batch['ego_state'].to(device)
        command = batch['command'].to(device)
        label_traj = batch['label_traj'].to(device)
        weight = batch['weight'].to(device)
        actual_ctrl = batch['actual_ctrl'].to(device)
        metrics = batch['per_step_metrics'].to(device)
        col_step = batch['collision_step'].to(device)

        with torch.amp.autocast('cuda', enabled=scaler.is_enabled()):
            pred = model(can_bus, ego_state, command)
            loss, _ = criterion(pred, label_traj, weight, actual_ctrl,
                                metrics, col_step)

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        n_steps += 1
        if max_steps and n_steps >= max_steps:
            break

    return total_loss / max(n_steps, 1)


def run_pilots(domains, train_dataset, val_dataset,
               fractions=None, pilot_epochs=1, batch_size=32,
               lr=1e-5, ckpt_path='', device='cuda',
               output_dir='results/mosaic_pilots', num_workers=2,
               max_steps_per_epoch=None,
               use_olor=False, olor_kwargs=None):
    """Run pilot training for each domain at each data fraction.

    Args:
        domains: {domain_id: [frame_indices]} from partition_domains.
        train_dataset: HugsimReplayDataset (split='train').
        val_dataset: HugsimReplayDataset (split='val').
        fractions: data fractions to test per domain (default [0.2..1.0]).
        pilot_epochs: training epochs per pilot run.
        batch_size: batch size for both train and val.
        lr: learning rate.
        ckpt_path: UniAD checkpoint for weight initialization.
        device: torch device string.
        output_dir: directory for pilot results JSON.
        num_workers: DataLoader workers.
        max_steps_per_epoch: cap steps per epoch (for debugging).
        use_olor: if True, use AdamWOLOR with weight rollback.
        olor_kwargs: dict with keys ``max_rollback``, ``min_rollback``,
            ``power`` (only used when *use_olor* is True).

    Returns:
        pilot_results: {domain_id: {frac: {nc, dac, ttc, c, pdms, ade}}}
    """
    if fractions is None:
        fractions = [0.2, 0.4, 0.6, 0.8, 1.0]

    os.makedirs(output_dir, exist_ok=True)

    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=_collate_fn,
        pin_memory=True, drop_last=False,
    )

    pilot_results = {}
    total_runs = len(domains) * len(fractions)
    run_idx = 0

    for did, indices in domains.items():
        pilot_results[did] = {}
        domain_size = len(indices)

        for frac in fractions:
            run_idx += 1
            n_select = max(1, int(domain_size * frac))
            selected = indices[:n_select]

            t0 = time.time()
            log.info("[%d/%d] Domain=%s frac=%.1f n=%d/%d",
                     run_idx, total_runs, did, frac, n_select, domain_size)

            model = _build_model(ckpt_path, device)
            criterion = _build_criterion().to(device)

            if use_olor and ckpt_path:
                from posttrain.optimizers import AdamWOLOR
                ok = olor_kwargs or {}
                max_rb = ok.get('max_rollback', 5e-3)
                min_rb = ok.get('min_rollback', 0.0)
                power = ok.get('power', 2.0)
                from scripts.phase2.finetune_A import Phase2PlanningModel
                tmp = Phase2PlanningModel(use_bev_surrogate=True)
                if os.path.exists(ckpt_path):
                    loaded = tmp.load_uniad_planning_weights(ckpt_path)
                else:
                    loaded = []
                del tmp
                loaded_set = set(loaded)
                pt_p = [p for n, p in model.named_parameters()
                        if n in loaded_set]
                new_p = [p for n, p in model.named_parameters()
                         if n not in loaded_set]
                groups = [{'params': pt_p, 'pretrained': True,
                           'back_level_max': max_rb / lr,
                           'back_level_min': min_rb,
                           'back_pow': power}]
                if new_p:
                    groups.append({'params': new_p, 'pretrained': False})
                optimizer = AdamWOLOR(groups, lr=lr, weight_decay=0.01)
            else:
                optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                              weight_decay=0.01)
            scaler = torch.amp.GradScaler('cuda')

            train_sampler = SubsetRandomSampler(selected)
            train_loader = DataLoader(
                train_dataset, batch_size=batch_size,
                sampler=train_sampler, num_workers=num_workers,
                collate_fn=_collate_fn, pin_memory=True, drop_last=True,
            )

            for ep in range(pilot_epochs):
                mean_loss = _train_one_pilot(
                    model, criterion, train_loader, optimizer, scaler,
                    device, max_steps=max_steps_per_epoch)

            val_metrics = _evaluate_submetrics(model, val_loader, device)

            elapsed = time.time() - t0
            log.info("  -> metrics=%s loss=%.4f elapsed=%.1fs",
                     {k: f"{v:.4f}" for k, v in val_metrics.items()},
                     mean_loss, elapsed)

            pilot_results[did][frac] = {
                'n_frames': n_select,
                **val_metrics,
                'train_loss': mean_loss,
                'elapsed_s': elapsed,
            }

            del model, criterion, optimizer, scaler
            torch.cuda.empty_cache()

    results_path = os.path.join(output_dir, 'pilot_results.json')
    with open(results_path, 'w') as f:
        json.dump(pilot_results, f, indent=2)
    log.info("Pilot results saved to %s", results_path)

    return pilot_results
