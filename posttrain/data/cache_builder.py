"""Phase 0-B: Cache builder — converts raw episode data to structured .pt files.

Core principle: NEVER cache raw images. Only metadata + aligned labels + optional
frozen BEV features. Raw images stay as video.mp4 for on-the-fly decoding.

Cache schema per episode (cache/frames/{ad}/{scenario}.pt):
    can_bus:                  Tensor[T, 18]
    lidar2img:                Tensor[T, 6, 4, 4]
    intrinsics:               Tensor[T, 6, 4, 4]
    l2g_r_mat:                Tensor[T, 3, 3]
    l2g_t:                    Tensor[T, 3]
    command:                  Tensor[T]
    ego_state:                Tensor[T, 10]
    planned_traj_global_5x3:  Tensor[T, 5, 3]
    planned_traj_lidar_6x2:   Tensor[T, 6, 2] | None
    per_step_metrics:         Tensor[T, 5]
    collision_step:           int
    termination_reason:       str
    shield_corrected_flag:    Tensor[T]  (bool)
    shield_corrected_traj_6x2: Tensor[T, 6, 2] | None
    video_path:               str
    episode_hdscore:          float
    teacher_quality_flag:     LongTensor[T]
    risk_bucket:              LongTensor[T]
    bev_pooled:               Tensor[T, 256] | None
"""

import json
import math
import os
import pickle
from pathlib import Path

import numpy as np
import torch

from scipy.spatial.transform import Rotation as SCR

EXPECTED_CAMS = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT',
                 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']

TEACHER_FLAG_VOCAB = {
    'adversarial_survival': 0,
    'cross_model_best': 1,
    'ego_shield_corrected': 2,
    'pre_collision_best': 3,
    'disk_recover_success': 4,
    'adaptive_cross_model': 5,
    'none': 6,
}
NONE_FLAG_ID = TEACHER_FLAG_VOCAB['none']


def fov2focal(fov, pixels):
    return pixels / (2 * math.tan(fov / 2))


def build_intrinsic_4x4(cam_intrinsic):
    """Build 4x4 intrinsic matrix from cam_params intrinsic dict."""
    K = np.eye(4)
    fovx = cam_intrinsic['fovx']
    fovy = cam_intrinsic['fovy']
    W = cam_intrinsic['W']
    H = cam_intrinsic['H']
    K[0, 0] = fov2focal(fovx, W)
    K[1, 1] = fov2focal(fovy, H)
    K[0, 2] = cam_intrinsic['cx']
    K[1, 2] = cam_intrinsic['cy']
    return K


def build_can_bus(info):
    """Construct 18-dim can_bus in training-style format (world-frame absolute pose).

    NOTE: This does NOT match UniAD dataparser format. See
    posttrain/utils/canbus_bridge.py for the field-level differences.
    """
    can_bus = np.zeros(18, dtype=np.float32)
    ego_pos = info.get('ego_pos', [0, 0, 0])
    ego_rot = info.get('ego_rot', [0, 0, 0])
    can_bus[0:3] = ego_pos[:3]
    try:
        quat = SCR.from_euler('XYZ', ego_rot).as_quat()
        can_bus[3:7] = quat
    except Exception:
        pass
    can_bus[7] = info.get('ego_velo', 0)
    can_bus[8] = info.get('ego_steer', 0)
    can_bus[9] = info.get('accelerate', 0)
    can_bus[10] = info.get('steer_rate', 0)
    return can_bus


def build_ego_state(info):
    """Build 10-dim ego_state: pos(3)+rot(3)+velo+steer+accel+steer_rate."""
    state = np.zeros(10, dtype=np.float32)
    ego_pos = info.get('ego_pos', [0, 0, 0])
    ego_rot = info.get('ego_rot', [0, 0, 0])
    state[0:3] = ego_pos[:3]
    state[3:6] = ego_rot[:3]
    state[6] = info.get('ego_velo', 0)
    state[7] = info.get('ego_steer', 0)
    state[8] = info.get('accelerate', 0)
    state[9] = info.get('steer_rate', 0)
    return state


def inverse_transform_global_to_ego(global_traj_5x3, ego_box):
    """Convert (5,3) global traj to (5,2) ego/LiDAR frame."""
    ego_x, ego_y = ego_box[0], ego_box[1]
    ego_yaw = ego_box[6]
    cos_yaw = math.cos(-ego_yaw)
    sin_yaw = math.sin(-ego_yaw)

    points = []
    for gx, gy, _gyaw in global_traj_5x3:
        dx = gx - ego_x
        dy = gy - ego_y
        local_x = dx * cos_yaw - dy * sin_yaw
        local_y = dx * sin_yaw + dy * cos_yaw
        points.append([-local_y, local_x])
    return np.array(points, dtype=np.float32)


def interpolate_5to6(pts_5x2):
    """Linearly extend 5 points to 6."""
    if len(pts_5x2) < 2:
        return pts_5x2
    delta = pts_5x2[-1] - pts_5x2[-2]
    extra = pts_5x2[-1] + delta
    return np.vstack([pts_5x2, extra[np.newaxis, :]])


def compute_risk_bucket_id(info, obj_boxes, npc_threshold=5.0, ttc_threshold=1.5):
    """Compute risk bucket (0-3) per frame.

    Encoding: 0 = 0-1_<1.5s, 1 = 0-1_>=1.5s, 2 = 2+_<1.5s, 3 = 2+_>=1.5s
    """
    ego_pos = np.array(info.get('ego_pos', [0, 0, 0]))[:2]
    npc_count = 0
    min_dist = float('inf')
    if obj_boxes is not None:
        for obj in obj_boxes:
            d = np.linalg.norm(np.array(obj[:2]) - ego_pos)
            if d < npc_threshold:
                npc_count += 1
            if d < min_dist:
                min_dist = d

    ego_velo = abs(info.get('ego_velo', 0))
    ttc = (min_dist / ego_velo) if (ego_velo > 0.1 and min_dist < 100) else float('inf')

    npc_hi = npc_count >= 2
    ttc_lo = ttc < ttc_threshold
    return int(npc_hi) * 2 + int(not ttc_lo)


def build_episode_cache(frames, infos, eval_data, episode_dir,
                        label_policy, simulation_root):
    """Build cache dict for a single episode.

    Args:
        frames: list of frame dicts from data.pkl
        infos: list of info dicts from infos.pkl
        eval_data: dict from eval.json
        episode_dir: path to episode directory
        label_policy: dict from label_recovery_policy.json
        simulation_root: root of simulation output for relative path
    """
    T = len(frames)
    policy_mode = label_policy.get('mode', 'teacher_rerun_only')

    can_bus_list = []
    lidar2img_list = []
    intrinsics_list = []
    l2g_r_list = []
    l2g_t_list = []
    command_list = []
    ego_state_list = []
    traj_global_list = []
    traj_lidar_list = []
    metrics_list = []
    shield_flag_list = []
    risk_bucket_list = []

    details = eval_data.get('details', {})

    for t in range(T):
        info = infos[t] if t < len(infos) else infos[-1]
        frame = frames[t]

        can_bus_list.append(build_can_bus(info))
        ego_state_list.append(build_ego_state(info))

        per_cam_l2i = []
        per_cam_K = []
        for cam_name in EXPECTED_CAMS:
            cam = info.get('cam_params', {}).get(cam_name, {})
            intr = cam.get('intrinsic', {})
            if isinstance(intr, dict) and 'fovx' in intr:
                K = build_intrinsic_4x4(intr)
            else:
                K = np.eye(4, dtype=np.float32)
            l2c = np.array(cam.get('l2c', np.eye(4)), dtype=np.float32)
            l2i = K @ l2c
            per_cam_l2i.append(l2i)
            per_cam_K.append(K)
        lidar2img_list.append(np.stack(per_cam_l2i))
        intrinsics_list.append(np.stack(per_cam_K))

        ego_rot = info.get('ego_rot', [0, 0, 0])
        r_mat = SCR.from_euler('XYZ', ego_rot).as_matrix().astype(np.float32)
        l2g_r_list.append(r_mat)
        ego_pos = np.array(info.get('ego_pos', [0, 0, 0]), dtype=np.float32)
        l2g_t_list.append(ego_pos[:3])

        cmd = info.get('command', 0)
        command_list.append(int(cmd) if cmd is not None else 0)

        traj_data = frame.get('planned_traj', {}).get('traj')
        if traj_data is not None:
            arr = np.array(traj_data, dtype=np.float32)
            if arr.shape == (5, 3):
                traj_global_list.append(arr)
            else:
                traj_global_list.append(np.zeros((5, 3), dtype=np.float32))
        else:
            traj_global_list.append(np.zeros((5, 3), dtype=np.float32))

        ego_box = frame.get('ego_box', info.get('ego_box'))
        if policy_mode in ('disk_recover', 'down_weight') and ego_box is not None:
            g53 = traj_global_list[-1]
            if isinstance(g53, np.ndarray) and g53.shape == (5, 3):
                g53_tuples = [(r[0], r[1], r[2]) for r in g53]
                recovered = inverse_transform_global_to_ego(g53_tuples, ego_box)
                recovered_6x2 = interpolate_5to6(recovered)
                traj_lidar_list.append(recovered_6x2)
            else:
                traj_lidar_list.append(np.zeros((6, 2), dtype=np.float32))
        else:
            traj_lidar_list.append(None)

        ts = (t + 1) * 0.25
        candidate_keys = [
            str(round(ts, 2)),
            str(ts),
            str(t),
            t,
        ]
        detail = {}
        for ck in candidate_keys:
            if ck in details:
                detail = details[ck]
                break
        if isinstance(detail, dict):
            m = [detail.get('nc', 0), detail.get('dac', 0),
                 detail.get('ttc', 0), detail.get('c', 0),
                 detail.get('pdms', 0)]
        else:
            m = [0, 0, 0, 0, 0]
        metrics_list.append(m)

        shield_flag_list.append(False)

        obj_boxes = frame.get('obj_boxes', [])
        risk_bucket_list.append(compute_risk_bucket_id(info, obj_boxes))

    collision_step = -1
    ep_meta = eval_data.get('episode_meta', {})
    if ep_meta.get('termination_reason') == 'collision':
        collision_step = T - 1

    has_lidar = (policy_mode in ('disk_recover', 'down_weight')
                 and all(x is not None for x in traj_lidar_list)
                 and len(traj_lidar_list) > 0)
    lidar_tensor = (torch.from_numpy(np.stack(traj_lidar_list))
                    if has_lidar else None)

    rel_video = os.path.join(
        os.path.relpath(episode_dir, simulation_root), 'video.mp4')

    cache_entry = {
        'can_bus': torch.from_numpy(np.stack(can_bus_list)),
        'lidar2img': torch.from_numpy(np.stack(lidar2img_list)),
        'intrinsics': torch.from_numpy(np.stack(intrinsics_list)),
        'l2g_r_mat': torch.from_numpy(np.stack(l2g_r_list)),
        'l2g_t': torch.from_numpy(np.stack(l2g_t_list)),
        'command': torch.tensor(command_list, dtype=torch.long),
        'ego_state': torch.from_numpy(np.stack(ego_state_list)),
        'planned_traj_global_5x3': torch.from_numpy(np.stack(traj_global_list)),
        'planned_traj_lidar_6x2': lidar_tensor,
        'per_step_metrics': torch.tensor(metrics_list, dtype=torch.float32),
        'collision_step': collision_step,
        'termination_reason': ep_meta.get('termination_reason', 'unknown'),
        'shield_corrected_flag': torch.tensor(shield_flag_list, dtype=torch.bool),
        'shield_corrected_traj_6x2': None,
        'video_path': rel_video,
        'episode_hdscore': eval_data.get('hdscore', 0.0),
        'teacher_quality_flag': torch.full((T,), NONE_FLAG_ID, dtype=torch.long),
        'risk_bucket': torch.tensor(risk_bucket_list, dtype=torch.long),
        'bev_pooled': None,
    }

    if policy_mode == 'down_weight':
        cache_entry['label_weight'] = 0.7

    return cache_entry


def write_teacher_flag_vocab(output_dir):
    """Write teacher_flag_vocab.json to cache directory."""
    path = os.path.join(output_dir, 'teacher_flag_vocab.json')
    with open(path, 'w') as f:
        json.dump(TEACHER_FLAG_VOCAB, f, indent=2)
    return path
