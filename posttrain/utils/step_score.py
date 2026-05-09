"""Per-step scoring — pure-function extraction from ScoreCalculator.

Provides `step_score()` for computing per-frame (nc, dac, ttc, c, pdms)
without requiring the full episode or GPU point clouds. Designed for
offline reward labeling and Phase 3/4 candidate evaluation.

Coordinate convention: all inputs in global frame (x, y, yaw).
"""

import math

import numpy as np
from shapely.geometry import Polygon as ShapelyPolygon

BOUNDARIES = {
    'max_abs_lat_accel': 4.89,
    'max_lon_accel': 2.40,
    'min_lon_accel': -4.05,
    'max_abs_yaw_accel': 1.93,
    'max_abs_lon_jerk': 8.37,
    'max_abs_yaw_rate': 0.95,
}

SCORE_WEIGHT = {'ttc': 5, 'c': 2}


def _create_rectangle(cx, cy, w, l, yaw):
    cos_yaw = np.cos(yaw)
    sin_yaw = np.sin(yaw)
    x_offs = [l / 2, l / 2, -l / 2, -l / 2]
    y_offs = [w / 2, -w / 2, -w / 2, w / 2]
    xs = [cx + xo * cos_yaw - yo * sin_yaw for xo, yo in zip(x_offs, y_offs)]
    ys = [cy + xo * sin_yaw + yo * cos_yaw for xo, yo in zip(x_offs, y_offs)]
    return ShapelyPolygon(zip(xs, ys))


def _no_collision_step(ego_box, planned_traj, obs_list):
    """Check no-collision for a single planned trajectory (no background).

    Args:
        ego_box: (x, y, z, w, l, h, yaw)
        planned_traj: (N, 3) array of (x, y, yaw) in global frame
        obs_list: list of (x, y, z, w, l, h, yaw)

    Returns:
        1.0 if no collision, 0.0 otherwise
    """
    _, _, _, ego_w, ego_l, _, _ = ego_box
    for pt in planned_traj:
        ego_poly = _create_rectangle(pt[0], pt[1], ego_w, ego_l, pt[2])
        for obs in obs_list:
            obs_x, obs_y, _, obs_w, obs_l, _, obs_yaw = obs
            obs_poly = _create_rectangle(obs_x, obs_y, obs_w, obs_l, obs_yaw)
            if ego_poly.intersects(obs_poly):
                return 0.0
    return 1.0


def _dac_step(ground_xy, planned_traj, ego_w, ego_l):
    """Single-step drivable area compliance (no background point cloud needed
    if `ground_xy` is the full ground plane in IMU coords).

    Falls back to 1.0 if ground_xy is None.
    """
    if ground_xy is None or len(ground_xy) == 0:
        return 1.0

    m, n = 2, 2
    dac = 1.0
    for pt in planned_traj:
        x, y, yaw = pt[0], pt[1], pt[2]
        c, s = np.cos(yaw), np.sin(yaw)
        R = np.array([[c, -s], [s, c]])
        ground_in_ego = (np.linalg.inv(R) @ (ground_xy + np.array([-x, -y])).T).T
        x_bins = np.linspace(-ego_l / 2, ego_l / 2, m + 1)
        y_bins = np.linspace(-ego_w / 2, ego_w / 2, n + 1)
        cnt = 0
        for xi in range(m):
            for yi in range(n):
                mask = (
                    (x_bins[xi] < ground_in_ego[:, 0])
                    & (ground_in_ego[:, 0] < x_bins[xi + 1])
                    & (y_bins[yi] < ground_in_ego[:, 1])
                    & (ground_in_ego[:, 1] < y_bins[yi + 1])
                )
                if mask.sum() > 0:
                    cnt += 1
        ratio = cnt / (m * n)
        if ratio < 0.3:
            return 0.0
        elif ratio < 0.5:
            dac = 0.5
    return dac


def _ttc_step(ego_box, planned_traj, obs_list, timestep, horizons=(0.5, 1.0)):
    """Time-to-collision: propagate trajectory forward by velocity * t."""
    for t in horizons:
        velocities = np.diff(planned_traj[:, :2], axis=0) / timestep
        velocities = np.vstack([velocities[0], velocities])
        new_traj = planned_traj.copy()
        new_traj[:, :2] += velocities * t
        nc = _no_collision_step(ego_box, new_traj, obs_list)
        if nc == 0.0:
            return 0.0
    return 1.0


def _comfort_step(planned_traj_ego, timestep):
    """Check kinematic comfort in ego-centric frame."""
    if len(planned_traj_ego) < 4:
        return 1.0

    traj = np.array(planned_traj_ego)
    x, y, yaw = traj[:, 0], traj[:, 1], traj[:, 2]

    dx = np.diff(x) / timestep
    dy = np.diff(y) / timestep
    speed = np.sqrt(dx ** 2 + dy ** 2)

    dyaw = np.diff(yaw)
    dyaw = np.where(dyaw > np.pi, dyaw - 2 * np.pi, dyaw)
    dyaw = np.where(dyaw < -np.pi, dyaw + 2 * np.pi, dyaw)
    yaw_rate = dyaw / timestep

    if len(speed) < 2:
        return 1.0
    accel = np.diff(speed) / timestep
    if len(accel) < 2:
        return 1.0
    jerk = np.diff(accel) / timestep
    yaw_accel = np.diff(yaw_rate) / timestep

    checks = [
        np.all(np.abs(accel) <= max(BOUNDARIES['max_lon_accel'],
                                     abs(BOUNDARIES['min_lon_accel']))),
        np.all(np.abs(jerk) <= BOUNDARIES['max_abs_lon_jerk']),
        np.all(np.abs(yaw_accel) <= BOUNDARIES['max_abs_yaw_accel']),
        np.all(np.abs(yaw_rate) <= BOUNDARIES['max_abs_yaw_rate']),
    ]
    return 1.0 if all(checks) else 0.0


def _transform_to_ego(planned_traj_global, ego_box):
    """Transform (N, 3) global traj to ego-centric frame."""
    ego_x, ego_y, _, _, _, _, ego_yaw = ego_box
    c, s = np.cos(-ego_yaw), np.sin(-ego_yaw)
    R = np.array([[c, -s], [s, c]])
    result = []
    for x, y, yaw in planned_traj_global:
        xy_rot = R @ np.array([x - ego_x, y - ego_y])
        result.append((xy_rot[0], xy_rot[1], yaw - ego_yaw))
    return np.array(result)


def step_score(ego_box, planned_traj_global, obs_list,
               ground_xy=None, timestep=0.5,
               ttc_horizons=(0.5, 1.0, 2.0)):
    """Compute per-step metrics for a single frame.

    Args:
        ego_box: (x, y, z, w, l, h, yaw) — global frame
        planned_traj_global: (N, 3) array of (x, y, yaw) — global frame,
            including ego position as the first row
        obs_list: list of NPC boxes (x, y, z, w, l, h, yaw)
        ground_xy: (M, 2) ground plane points in IMU coordinates, or None
        timestep: time between planned trajectory points (default 0.5s)
        ttc_horizons: TTC check horizons in seconds (default up to 2s)

    Returns:
        dict with keys: nc, dac, ttc, c, pdms
    """
    _, _, _, ego_w, ego_l, _, _ = ego_box

    nc = _no_collision_step(ego_box, planned_traj_global, obs_list)
    dac = _dac_step(ground_xy, planned_traj_global, ego_w, ego_l)
    ttc = _ttc_step(ego_box, planned_traj_global, obs_list,
                    timestep, horizons=ttc_horizons)

    ego_traj = _transform_to_ego(planned_traj_global, ego_box)
    c = _comfort_step(ego_traj, timestep)

    w_ttc = SCORE_WEIGHT['ttc']
    w_c = SCORE_WEIGHT['c']
    pdms = nc * dac * (w_ttc * ttc + w_c * c) / (w_ttc + w_c)

    return {'nc': nc, 'dac': dac, 'ttc': ttc, 'c': c, 'pdms': pdms}


def step_score_from_cache(cache, frame_idx, ground_xy=None):
    """Convenience wrapper: extract inputs from a cache dict.

    Requires cache to have data.pkl-style 'frames' key, or at minimum
    'ego_box', 'obj_boxes', 'planned_traj' per frame.
    """
    frames = cache.get('frames', [])
    if frame_idx >= len(frames):
        return {'nc': 0, 'dac': 0, 'ttc': 0, 'c': 0, 'pdms': 0}

    frame = frames[frame_idx]
    ego_box = frame['ego_box']
    obs_list = frame.get('obj_boxes', [])
    traj_data = frame.get('planned_traj', {}).get('traj', [])
    timestep = frame.get('planned_traj', {}).get('timestep', 0.5)

    if len(traj_data) < 2:
        return {'nc': 0, 'dac': 0, 'ttc': 0, 'c': 0, 'pdms': 0}

    ego_x, ego_y, _, _, _, _, ego_yaw = ego_box
    planned_traj = np.concatenate(
        ([np.array([ego_x, ego_y, ego_yaw])], np.array(traj_data)), axis=0)

    return step_score(ego_box, planned_traj, obs_list,
                      ground_xy=ground_xy, timestep=timestep)
