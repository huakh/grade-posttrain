"""Coordinate bridge between cache_builder and UniAD/BEVFormer can_bus formats.

Two independent can_bus semantics exist in this project:

  A) "training-style" (cache_builder.build_can_bus):
     - [0:3] = ego_pos in world frame
     - [3:7] = quaternion [x,y,z,w] from euler('XYZ', ego_rot)
     - [7]   = ego_velo (scalar)
     - [8]   = ego_steer
     - [9]   = accelerate
     - [10]  = steer_rate
     - [11:] = 0

  B) "bevformer-style" (dataparser.parse_raw):
     - [0:3] = OPENCV2IMU @ ego_pos, z zeroed
     - [3:7] = quaternion [w,x,y,z] from euler('XYZ', imu_rot)
     - [7:10]= 0 (accel commented out)
     - [10:13]= [0, 0, -steer_rate]
     - [13:16]= [forward_velo, 0, 0]
     - [-2]  = yaw (radians, IMU frame)
     - [-1]  = yaw (degrees, IMU frame)

BEVFormer (PerceptionTransformer.get_bev_features) consumes B-style can_bus
AFTER a delta transform applied by uniad_e2e.forward_test.  When calling
get_bevs() directly (T7), the delta must be applied manually.
"""

import math
import copy

import numpy as np
from scipy.spatial.transform import Rotation as SCR

OPENCV2IMU = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=np.float64)
OPENCV2LIDAR = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)

UNIAD_E2E_CAMERAS = [
    'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT',
    'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT',
]


def _fov2focal(fov, pixels):
    return pixels / (2 * math.tan(fov / 2))


def _get_intrinsic_4x4(intrin_dict):
    """Build 4x4 intrinsic from cam_params intrinsic dict (same as dataparser)."""
    fovx, fovy = intrin_dict['fovx'], intrin_dict['fovy']
    h, w = intrin_dict['H'], intrin_dict['W']
    K = np.eye(4)
    K[0, 0] = _fov2focal(fovx, w)
    K[1, 1] = _fov2focal(fovy, h)
    K[0, 2] = intrin_dict['cx']
    K[1, 2] = intrin_dict['cy']
    return K


# ── Converter A: training-style (for T5 pipe client) ──────────────────────

def build_canbus_training_style(info):
    """Replicate cache_builder.build_can_bus + build_ego_state.

    Returns (can_bus_18, ego_state_10) as np.float32 arrays.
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

    ego_state = np.zeros(10, dtype=np.float32)
    ego_state[0:3] = ego_pos[:3]
    ego_state[3:6] = ego_rot[:3]
    ego_state[6] = info.get('ego_velo', 0)
    ego_state[7] = info.get('ego_steer', 0)
    ego_state[8] = info.get('accelerate', 0)
    ego_state[9] = info.get('steer_rate', 0)

    return can_bus, ego_state


# ── Converter B: bevformer-style (for T7 BEV extraction) ──────────────────

def build_canbus_bevformer_style(info, prev_canbus_raw=None):
    """Build 18-d can_bus in dataparser.parse_raw format, with delta applied.

    Args:
        info: HUGSim info dict with ego_pos, ego_rot, ego_velo, etc.
        prev_canbus_raw: raw (pre-delta) can_bus from previous frame, or None
                         for the first frame of an episode.

    Returns:
        (canbus_delta, canbus_raw): both np.float64 arrays of shape (18,).
        canbus_delta has [0:3] and [-1] converted to deltas (for BEVFormer).
        canbus_raw is the absolute version, to be passed as prev_canbus_raw
        for the next frame.
    """
    ego_rot = np.asarray(info.get('ego_rot', [0, 0, 0]), dtype=np.float64)

    imu_rot = np.array([0.0, 0.0, -ego_rot[1]])

    f2w = np.eye(4)
    f2w[:3, :3] = SCR.from_euler('XYZ', ego_rot).as_matrix()
    f2w[:3, 3] = info.get('ego_pos', [0, 0, 0])

    canbus_raw = np.zeros(18, dtype=np.float64)

    canbus_raw[:3] = OPENCV2IMU @ f2w[:3, 3]
    canbus_raw[2] = 0.0

    v_quat = SCR.from_euler('XYZ', imu_rot).as_quat()[[3, 0, 1, 2]]
    canbus_raw[3:7] = v_quat

    canbus_raw[10:13] = np.array([0.0, 0.0, -info.get('steer_rate', 0)])
    canbus_raw[13:16] = np.array([info.get('ego_velo', 0), 0.0, 0.0])

    yaw = imu_rot[2]
    if yaw < 0:
        yaw += np.pi * 2
    canbus_raw[-2] = yaw
    canbus_raw[-1] = yaw / np.pi * 180

    canbus_delta = copy.deepcopy(canbus_raw)
    if prev_canbus_raw is None:
        canbus_delta[:3] = 0.0
        canbus_delta[-1] = 0.0
    else:
        canbus_delta[:3] -= prev_canbus_raw[:3]
        canbus_delta[-1] -= prev_canbus_raw[-1]

    return canbus_delta, canbus_raw


# ── Converter C: rescaled lidar2img (for T7 BEV extraction) ───────────────

def build_lidar2img_rescaled(cam_params, cameras=None):
    """Build lidar2img with 2x rescaled intrinsics (matching dataparser).

    Args:
        cam_params: dict mapping cam_name -> {'intrinsic': {...}, 'l2c': 4x4}
        cameras: ordered list of camera names; defaults to UNIAD_E2E_CAMERAS.

    Returns:
        (l2imgs, intrinsics): each a list of np.ndarray(4,4).
        l2imgs uses rescale_K @ l2c; intrinsics is the original K.
    """
    if cameras is None:
        cameras = UNIAD_E2E_CAMERAS

    l2imgs = []
    intrinsics = []
    for cam in cameras:
        cp = cam_params[cam]
        K = _get_intrinsic_4x4(cp['intrinsic'])
        rescale_K = np.copy(K)
        rescale_K[0, 0] *= 2
        rescale_K[0, 2] *= 2
        rescale_K[1, 1] *= 2
        rescale_K[1, 2] *= 2

        l2c = np.asarray(cp['l2c'], dtype=np.float64)
        l2imgs.append(rescale_K @ l2c)
        intrinsics.append(K)

    return l2imgs, intrinsics


# ── Converter for l2g (for completeness, used by T7) ──────────────────────

def build_l2g(info):
    """Build lidar-to-global rotation matrix and translation."""
    ego_rot = np.asarray(info.get('ego_rot', [0, 0, 0]), dtype=np.float64)
    lidar_rot = np.array([0.0, 0.0, ego_rot[1]])

    f2w = np.eye(4)
    f2w[:3, :3] = SCR.from_euler('XYZ', ego_rot).as_matrix()
    f2w[:3, 3] = info.get('ego_pos', [0, 0, 0])

    l2g_r_mat = SCR.from_euler('XYZ', lidar_rot).as_matrix()
    l2g_t = OPENCV2LIDAR @ f2w[:3, 3]

    return l2g_r_mat.astype(np.float32), l2g_t.astype(np.float32)
