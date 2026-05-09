"""MOSAIC Step 4: Greedy iterative mixture optimization.

Given fitted scaling laws for each (domain, metric), iteratively
allocates a data budget across domains to maximize the aggregate
PDMS utility function.

PDMS = nc * dac * (5*ttc + 2*c) / 7

Reference: MOSAIC (arXiv:2604.08366), Algorithm 1
"""

import json
import logging
from copy import deepcopy

import numpy as np

from posttrain.mosaic.scaling_law import predict_metric

log = logging.getLogger(__name__)

METRICS = ['nc', 'dac', 'ttc', 'c']
TTC_WEIGHT = 5.0
C_WEIGHT = 2.0


def pdms_utility(nc, dac, ttc, c):
    """Compute PDMS from sub-metrics.

    Formula: pdms = nc * dac * (5*ttc + 2*c) / 7
    Matches posttrain/utils/step_score.py.
    """
    return nc * dac * (TTC_WEIGHT * ttc + C_WEIGHT * c) / (TTC_WEIGHT + C_WEIGHT)


def _compute_global_metrics(allocation, scaling_params, domain_sizes):
    """Predict global sub-metrics as weighted average across domains.

    Each domain's sub-metric is predicted by its scaling law at the
    allocated sample count. The global value is a sample-weighted average.
    """
    total_n = sum(allocation.values())
    if total_n == 0:
        return {m: 0.0 for m in METRICS}

    global_metrics = {m: 0.0 for m in METRICS}
    for did, n_alloc in allocation.items():
        if n_alloc == 0:
            continue
        for m in METRICS:
            params = scaling_params[did].get(m)
            if params is None:
                val = 0.5
            else:
                val = predict_metric(params, n_alloc)
            global_metrics[m] += val * n_alloc

    for m in METRICS:
        global_metrics[m] /= total_n

    return global_metrics


def _compute_utility(allocation, scaling_params, domain_sizes):
    """Compute aggregate PDMS utility for a given allocation."""
    gm = _compute_global_metrics(allocation, scaling_params, domain_sizes)
    return pdms_utility(gm['nc'], gm['dac'], gm['ttc'], gm['c'])


def optimize_mixture(scaling_params, domain_sizes, budget_ratio=1.0,
                     batch_size=100):
    """MOSAIC Algorithm 1: Greedy iterative data selection.

    At each step, the domain whose next batch of data yields the
    highest marginal utility gain is selected. Repeats until the
    total budget is exhausted.

    Args:
        scaling_params: {domain_id: {metric: {a, b, c, ...}}}
            from fit_scaling_laws.
        domain_sizes: {domain_id: total_frames_available}.
        budget_ratio: fraction of total frames to allocate (0-1).
        batch_size: frames to add per iteration.

    Returns:
        allocation: {domain_id: n_selected_frames}
        optimization_log: list of dicts tracking each iteration
    """
    total_available = sum(domain_sizes.values())
    budget = int(total_available * budget_ratio)

    allocation = {did: 0 for did in domain_sizes}
    optimization_log = []

    current_used = 0
    iteration = 0

    log.info("Starting MOSAIC mixture optimization: budget=%d (%.0f%% of %d), "
             "batch_size=%d, %d domains",
             budget, budget_ratio * 100, total_available, batch_size,
             len(domain_sizes))

    while current_used < budget:
        remaining = budget - current_used
        step_batch = min(batch_size, remaining)

        best_domain = None
        best_gain = -np.inf
        current_utility = _compute_utility(
            allocation, scaling_params, domain_sizes)

        for did in domain_sizes:
            if allocation[did] >= domain_sizes[did]:
                continue

            trial = dict(allocation)
            add = min(step_batch, domain_sizes[did] - allocation[did])
            trial[did] += add

            trial_utility = _compute_utility(
                trial, scaling_params, domain_sizes)
            gain = trial_utility - current_utility

            if gain > best_gain:
                best_gain = gain
                best_domain = did

        if best_domain is None:
            log.info("All domains exhausted at iteration %d", iteration)
            break

        add = min(step_batch,
                  domain_sizes[best_domain] - allocation[best_domain])
        allocation[best_domain] += add
        current_used += add

        if iteration % 50 == 0 or current_used >= budget:
            new_utility = _compute_utility(
                allocation, scaling_params, domain_sizes)
            optimization_log.append({
                'iteration': iteration,
                'domain': best_domain,
                'added': add,
                'total_used': current_used,
                'utility': new_utility,
                'gain': best_gain,
            })
            if iteration % 200 == 0:
                log.info("  iter=%d used=%d/%d utility=%.6f last_domain=%s",
                         iteration, current_used, budget,
                         new_utility, best_domain)

        iteration += 1

    final_utility = _compute_utility(
        allocation, scaling_params, domain_sizes)
    final_metrics = _compute_global_metrics(
        allocation, scaling_params, domain_sizes)

    log.info("=== Mixture Optimization Complete ===")
    log.info("  Total allocated: %d / %d (%.1f%%)",
             current_used, total_available,
             100 * current_used / max(total_available, 1))
    log.info("  Final utility (PDMS): %.6f", final_utility)
    log.info("  Final sub-metrics: %s",
             {k: f"{v:.4f}" for k, v in final_metrics.items()})
    log.info("  Allocation: %s", allocation)

    return allocation, optimization_log


def save_allocation(allocation, optimization_log, output_dir):
    """Save allocation and optimization log to JSON files."""
    alloc_path = f"{output_dir}/allocation.json"
    with open(alloc_path, 'w') as f:
        json.dump(allocation, f, indent=2)

    log_path = f"{output_dir}/optimization_log.json"
    with open(log_path, 'w') as f:
        json.dump(optimization_log, f, indent=2)

    log.info("Allocation saved to %s", alloc_path)
