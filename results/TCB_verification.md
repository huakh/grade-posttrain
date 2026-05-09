# TCB Verification Report

## Test Episode
`links/outputs/simulation/iteropt_baseline_uniad/scene-0038/scene-0038_1npc_front_standard/iter_03`
49 frames loaded from infos.pkl.

## Results

| Test | Description | Status |
|------|-------------|--------|
| 1 | Converter A vs cache_builder (training-style) | PASS |
| 2 | Converter B vs dataparser reference (bevformer-style) | PASS |
| 3 | Multi-frame delta semantics (3 frames) | PASS |
| 4 | Converter C lidar2img rescaled (all 6 cameras) | PASS |
| 5 | build_l2g vs dataparser reference | PASS |

## Field-by-Field Comparison (Style A vs Style B)

Confirmed the following DIFFERS fields match the documented incompatibility:

| Index | Field | Style A (training) | Style B (bevformer) | Notes |
|-------|-------|-------------------|--------------------:|-------|
| [3] | quat_0 | 0.0 (x, scipy order) | 1.0 (w, reordered) | Different quat ordering + imu_rot |
| [6] | quat_3 | 1.0 (w) | 0.0 (z) | Same as above |
| [7] | slot_7 | 1.0 (ego_velo) | 0.0 (unused) | Training stores scalar velo here |
| [13] | slot_13 | 0.0 (unused) | 1.0 (forward_velo) | BEVFormer stores velo here |

## Delta Verification (3 consecutive frames)

- Frame 0: delta_pos=[0.00, 0.00, 0.00], delta_yaw=0.00 deg (first frame, correct)
- Frame 1: delta_pos=0.4375m, delta_yaw=0.93 deg (reasonable for 0.25s @ ~1.75m/s)
- Frame 2: delta_pos=0.5932m, delta_yaw=2.34 deg (reasonable, slight acceleration + turning)

## Conclusion

All three converters are verified. TCB PASSED.

- **Converter A** can be directly used in T5 pipe client.
- **Converter B** can be used in T7 img_metas construction (with delta).
- **Converter C** produces lidar2img matching dataparser exactly (atol < 1e-5).

Fixed misleading comment in cache_builder.py L73.
