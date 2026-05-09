"""MOSAIC Step 3: Neural scaling law fitting.

For each (domain, metric) pair, fits a power-law model
    G_r(n) = c - a * n^(-b)
using pilot run results from Step 2.

The MOSAIC paper models generalization *error* (decreasing) as
a*n^(-b)+c. Since our sub-metrics (nc, dac, ttc, c) are quality
scores that *increase* with data, we use the complementary form
G(n) = c - a*n^(-b), which increases monotonically toward c.

Reference: MOSAIC (arXiv:2604.08366), Section 3
"""

import json
import logging
import warnings

import numpy as np
from scipy.optimize import curve_fit, OptimizeWarning

log = logging.getLogger(__name__)

METRICS = ['nc', 'dac', 'ttc', 'c']


def power_law(n, a, b, c):
    """G(n) = c - a * n^(-b)  — increasing quality metric."""
    return c - a * np.power(np.maximum(n, 1.0), -b)


def _linear_fallback(ns, vs):
    """Simple linear extrapolation as fallback when power-law fails.

    Returns (a, b, c) where a=slope, b=0, c=intercept so that
    predict_metric handles it as a constant at c (the last observed value).
    """
    if len(ns) < 2:
        return (0.0, 0.0, float(np.mean(vs)) if len(vs) else 0.5)
    return (0.0, 0.0, float(vs[-1]))


def _r_squared(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot < 1e-12:
        return 1.0
    return 1.0 - ss_res / ss_tot


def fit_scaling_laws(pilot_results, metrics=None):
    """Fit power-law scaling models from pilot run data.

    Args:
        pilot_results: {domain_id: {frac: {nc, dac, ttc, c, n_frames, ...}}}
            as returned by pilot_runner.run_pilots.
        metrics: list of metric names to fit (default: nc/dac/ttc/c).

    Returns:
        scaling_params: {domain_id: {metric: {'a': float, 'b': float,
                        'c': float, 'r_squared': float, 'method': str}}}
    """
    if metrics is None:
        metrics = METRICS

    scaling_params = {}

    for did, frac_data in pilot_results.items():
        scaling_params[did] = {}

        ns = []
        metric_vals = {m: [] for m in metrics}
        for frac_str, result in sorted(frac_data.items(),
                                       key=lambda x: float(x[0])):
            n = result['n_frames']
            ns.append(float(n))
            for m in metrics:
                metric_vals[m].append(float(result[m]))

        ns_arr = np.array(ns)

        for m in metrics:
            vs_arr = np.array(metric_vals[m])
            n_points = len(ns_arr)

            if n_points < 3:
                a, b, c = _linear_fallback(ns_arr, vs_arr)
                scaling_params[did][m] = {
                    'a': a, 'b': b, 'c': c,
                    'r_squared': 0.0, 'method': 'linear_fallback',
                    'n_points': n_points,
                }
                log.warning("Domain %s metric %s: only %d points, "
                            "using linear fallback", did, m, n_points)
                continue

            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', OptimizeWarning)
                    v_max = float(np.max(vs_arr))
                    v_min = float(np.min(vs_arr))
                    v_range = max(v_max - v_min, 0.01)
                    popt, _ = curve_fit(
                        power_law, ns_arr, vs_arr,
                        p0=[v_range, 0.5, min(v_max * 1.05, 1.0)],
                        bounds=([0, 1e-6, 0], [np.inf, 2.0, 1.0]),
                        maxfev=5000,
                    )
                a_fit, b_fit, c_fit = popt
                y_pred = power_law(ns_arr, *popt)
                r2 = _r_squared(vs_arr, y_pred)

                scaling_params[did][m] = {
                    'a': float(a_fit),
                    'b': float(b_fit),
                    'c': float(c_fit),
                    'r_squared': float(r2),
                    'method': 'power_law',
                    'n_points': n_points,
                }

                if r2 < 0.5:
                    log.warning("Domain %s metric %s: poor fit R²=%.3f",
                                did, m, r2)

            except (RuntimeError, ValueError) as e:
                a, b, c = _linear_fallback(ns_arr, vs_arr)
                scaling_params[did][m] = {
                    'a': a, 'b': b, 'c': c,
                    'r_squared': 0.0, 'method': 'linear_fallback',
                    'n_points': n_points,
                    'error': str(e),
                }
                log.warning("Domain %s metric %s: curve_fit failed (%s), "
                            "using linear fallback", did, m, e)

    _log_summary(scaling_params)
    return scaling_params


def predict_metric(params, n):
    """Predict a metric value given fitted parameters and sample count.

    Args:
        params: dict with keys a, b, c (from fit_scaling_laws).
        n: number of samples.

    Returns:
        Predicted metric value, clamped to [0, 1].
    """
    a, b, c = params['a'], params['b'], params['c']
    if params.get('method') == 'linear_fallback':
        return float(np.clip(c, 0, 1))
    val = power_law(float(n), a, b, c)
    return float(np.clip(val, 0, 1))


def save_scaling_params(scaling_params, output_path):
    """Write scaling parameters to JSON."""
    with open(output_path, 'w') as f:
        json.dump(scaling_params, f, indent=2)
    log.info("Scaling parameters saved to %s", output_path)


def load_scaling_params(path):
    """Load scaling parameters from JSON."""
    with open(path) as f:
        return json.load(f)


def _log_summary(scaling_params):
    """Log a table-style summary of all fitted scaling laws."""
    log.info("=== Scaling Law Summary ===")
    for did in sorted(scaling_params):
        parts = []
        for m in METRICS:
            if m in scaling_params[did]:
                p = scaling_params[did][m]
                parts.append(f"{m}: R²={p['r_squared']:.3f} "
                             f"({p['method']})")
        log.info("  %-25s %s", did, ' | '.join(parts))
