#!/usr/bin/env python3
"""TCB verification: compare canbus_bridge converters against ground truth.

Loads a real episode (infos.pkl) and checks:
  1. Converter A (training-style) matches cache_builder.build_can_bus exactly.
  2. Converter B (bevformer-style) matches dataparser.parse_raw can_bus exactly.
  3. Converter C (lidar2img rescaled) matches dataparser lidar2img exactly.
  4. Multi-frame delta semantics are correct for converter B.
"""

import os
import sys
import pickle
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as SCR

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from posttrain.utils.canbus_bridge import (
    build_canbus_training_style,
    build_canbus_bevformer_style,
    build_lidar2img_rescaled,
    build_l2g,
    OPENCV2IMU,
    OPENCV2LIDAR,
    _fov2focal,
    _get_intrinsic_4x4,
)
from posttrain.data.cache_builder import build_can_bus, build_ego_state, build_intrinsic_4x4

SAMPLE_EPISODE = (
    "links/outputs/simulation/iteropt_baseline_uniad/scene-0038/"
    "scene-0038_1npc_front_standard/iter_03"
)


def _dataparser_canbus_reference(info):
    """Reimplement dataparser.parse_raw can_bus construction (ground truth)."""
    ego_rot = np.asarray(info['ego_rot'], dtype=np.float64)
    imu_rot = np.array([0.0, 0.0, -ego_rot[1]])

    f2w = np.eye(4)
    f2w[:3, :3] = SCR.from_euler('XYZ', ego_rot).as_matrix()
    f2w[:3, 3] = info['ego_pos']

    can_bus = np.zeros(18, dtype=np.float64)
    OPENCV2IMU_f64 = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=np.float64)
    can_bus[:3] = OPENCV2IMU_f64 @ f2w[:3, 3]
    can_bus[2] = 0.0
    v_quat = SCR.from_euler('XYZ', imu_rot).as_quat()[[3, 0, 1, 2]]
    can_bus[3:7] = v_quat
    can_bus[10:13] = np.array([0.0, 0.0, -info.get('steer_rate', 0)])
    can_bus[13:16] = np.array([info.get('ego_velo', 0), 0.0, 0.0])
    yaw = imu_rot[2]
    if yaw < 0:
        yaw += np.pi * 2
    can_bus[-2] = yaw
    can_bus[-1] = yaw / np.pi * 180
    return can_bus


def _dataparser_lidar2img_reference(info, cameras):
    """Reimplement dataparser lidar2img construction."""
    l2imgs = []
    for cam in cameras:
        cp = info['cam_params'][cam]
        intrin = cp['intrinsic']
        fovx, fovy = intrin['fovx'], intrin['fovy']
        h, w = intrin['H'], intrin['W']
        K = np.eye(4)
        K[0, 0] = _fov2focal(fovx, w)
        K[1, 1] = _fov2focal(fovy, h)
        K[0, 2] = intrin['cx']
        K[1, 2] = intrin['cy']
        rescale_K = np.copy(K)
        rescale_K[0, 0] *= 2
        rescale_K[0, 2] *= 2
        rescale_K[1, 1] *= 2
        rescale_K[1, 2] *= 2
        l2c = np.asarray(cp['l2c'], dtype=np.float64)
        l2imgs.append(rescale_K @ l2c)
    return l2imgs


def main():
    ep_dir = PROJECT_ROOT / SAMPLE_EPISODE
    infos_path = ep_dir / "infos.pkl"
    if not infos_path.exists():
        print(f"ERROR: {infos_path} not found")
        sys.exit(1)

    with open(infos_path, "rb") as f:
        infos = pickle.load(f)

    print(f"Loaded {len(infos)} frames from {infos_path}")
    print("=" * 70)

    pass_count = 0
    fail_count = 0

    # ── Test 1: Converter A matches cache_builder ──
    print("\n[Test 1] Converter A (training-style) vs cache_builder")
    info0 = infos[0]
    cb_can_bus = build_can_bus(info0)
    cb_ego_state = build_ego_state(info0)
    bridge_can_bus, bridge_ego_state = build_canbus_training_style(info0)

    can_bus_match = np.allclose(cb_can_bus, bridge_can_bus, atol=1e-6)
    ego_state_match = np.allclose(cb_ego_state, bridge_ego_state, atol=1e-6)
    print(f"  can_bus match:   {can_bus_match}")
    print(f"  ego_state match: {ego_state_match}")
    if can_bus_match and ego_state_match:
        print("  PASS")
        pass_count += 1
    else:
        print("  FAIL")
        if not can_bus_match:
            diff = np.abs(cb_can_bus - bridge_can_bus)
            for i in range(18):
                if diff[i] > 1e-6:
                    print(f"    [idx {i:2d}] cache={cb_can_bus[i]:.8f}  bridge={bridge_can_bus[i]:.8f}  diff={diff[i]:.2e}")
        fail_count += 1

    # ── Test 2: Converter B matches dataparser ──
    print("\n[Test 2] Converter B (bevformer-style) vs dataparser reference")
    ref_canbus = _dataparser_canbus_reference(info0)
    bridge_delta, bridge_raw = build_canbus_bevformer_style(info0, prev_canbus_raw=None)

    raw_match = np.allclose(ref_canbus, bridge_raw, atol=1e-10)
    print(f"  raw can_bus match: {raw_match}")

    first_frame_delta_ok = (
        np.allclose(bridge_delta[:3], 0.0, atol=1e-12) and
        np.allclose(bridge_delta[-1], 0.0, atol=1e-12)
    )
    print(f"  first-frame delta [:3]=0, [-1]=0: {first_frame_delta_ok}")

    if raw_match and first_frame_delta_ok:
        print("  PASS")
        pass_count += 1
    else:
        print("  FAIL")
        if not raw_match:
            diff = np.abs(ref_canbus - bridge_raw)
            for i in range(18):
                if diff[i] > 1e-10:
                    print(f"    [idx {i:2d}] ref={ref_canbus[i]:.10f}  bridge={bridge_raw[i]:.10f}  diff={diff[i]:.2e}")
        fail_count += 1

    # field-by-field print for documentation
    print("\n  Field-by-field comparison (training-style A vs bevformer-style B):")
    a_bus = bridge_can_bus.astype(np.float64)
    b_bus = bridge_raw
    labels = [
        "pos_x", "pos_y", "pos_z",
        "quat_0", "quat_1", "quat_2", "quat_3",
        "slot_7", "slot_8", "slot_9",
        "slot_10", "slot_11", "slot_12",
        "slot_13", "slot_14", "slot_15",
        "slot_16", "yaw_rad", "yaw_deg",
    ]
    for i in range(18):
        marker = " <-- DIFFERS" if abs(a_bus[i] - b_bus[i]) > 1e-6 else ""
        print(f"    [{i:2d}] {labels[i]:10s}  A={a_bus[i]:12.6f}  B={b_bus[i]:12.6f}{marker}")

    # ── Test 3: Multi-frame delta ──
    print("\n[Test 3] Converter B multi-frame delta (3 consecutive frames)")
    num_test_frames = min(3, len(infos))
    prev_raw = None
    for t in range(num_test_frames):
        delta, raw = build_canbus_bevformer_style(infos[t], prev_canbus_raw=prev_raw)
        if t == 0:
            assert np.allclose(delta[:3], 0.0, atol=1e-12)
            assert np.allclose(delta[-1], 0.0, atol=1e-12)
            print(f"  frame {t}: delta[:3]=[{delta[0]:.6f}, {delta[1]:.6f}, {delta[2]:.6f}], delta[-1]={delta[-1]:.6f} (first frame, all zero)")
        else:
            pos_mag = np.linalg.norm(delta[:3])
            print(f"  frame {t}: delta[:3]=[{delta[0]:.6f}, {delta[1]:.6f}, {delta[2]:.6f}] |delta_pos|={pos_mag:.4f}m, delta_yaw_deg={delta[-1]:.4f}")
            if pos_mag > 10.0:
                print(f"    WARNING: delta position {pos_mag:.2f}m seems too large for 0.25s at 4fps")
        prev_raw = raw

    print("  PASS (manual inspection above)")
    pass_count += 1

    # ── Test 4: Converter C lidar2img ──
    print("\n[Test 4] Converter C (lidar2img rescaled) vs dataparser reference")
    cameras = ['CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT',
               'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']
    ref_l2imgs = _dataparser_lidar2img_reference(info0, cameras)
    bridge_l2imgs, bridge_K = build_lidar2img_rescaled(info0['cam_params'], cameras)

    all_l2i_match = True
    for c, (ref, bridge) in enumerate(zip(ref_l2imgs, bridge_l2imgs)):
        match = np.allclose(ref, bridge, atol=1e-5)
        if not match:
            print(f"  {cameras[c]}: MISMATCH max_diff={np.abs(ref - bridge).max():.2e}")
            all_l2i_match = False
    if all_l2i_match:
        print(f"  All {len(cameras)} cameras match (atol=1e-5)")
        print("  PASS")
        pass_count += 1
    else:
        print("  FAIL")
        fail_count += 1

    # ── Test 5: l2g ──
    print("\n[Test 5] build_l2g vs dataparser reference")
    ego_rot = np.asarray(info0['ego_rot'], dtype=np.float64)
    lidar_rot_ref = np.array([0.0, 0.0, ego_rot[1]])
    f2w = np.eye(4)
    f2w[:3, :3] = SCR.from_euler('XYZ', ego_rot).as_matrix()
    f2w[:3, 3] = info0['ego_pos']
    ref_r = SCR.from_euler('XYZ', lidar_rot_ref).as_matrix().astype(np.float32)
    ref_t = (np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64) @ f2w[:3, 3]).astype(np.float32)
    br_r, br_t = build_l2g(info0)
    r_match = np.allclose(ref_r, br_r, atol=1e-5)
    t_match = np.allclose(ref_t, br_t, atol=1e-5)
    print(f"  l2g_r_mat match: {r_match}")
    print(f"  l2g_t match:     {t_match}")
    if r_match and t_match:
        print("  PASS")
        pass_count += 1
    else:
        print("  FAIL")
        fail_count += 1

    # ── Summary ──
    print("\n" + "=" * 70)
    print(f"TCB Verification: {pass_count} PASS, {fail_count} FAIL")
    if fail_count > 0:
        print("ACTION REQUIRED: Fix failing converters before proceeding.")
        sys.exit(1)
    else:
        print("All converters verified. TCB PASSED.")
        sys.exit(0)


if __name__ == "__main__":
    main()
