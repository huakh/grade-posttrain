"""Build img_metas dict compatible with UniAD BEVFormer.

Uses TCB converters B (canbus_bevformer_style) and C (lidar2img_rescaled)
to construct the exact dict structure expected by UniAD's forward pass.
"""

import cv2
import numpy as np
import torch
import mmcv

from posttrain.utils.canbus_bridge import (
    build_canbus_bevformer_style,
    build_lidar2img_rescaled,
)
from posttrain.utils.video_split import (
    UNIAD_CAM_ORDER,
    split_frame,
    TARGET_H, TARGET_W,
)

IMG_NORM_CFG = {
    'mean': np.array([103.530, 116.280, 123.675]),
    'std': np.array([1.0, 1.0, 1.0]),
    'to_rgb': False,
}


def build_img_metas_for_frame(info, prev_canbus_raw=None, cameras=None):
    """Build img_metas dict for a single frame (no images).

    Args:
        info: per-frame info dict from infos.pkl
        prev_canbus_raw: raw can_bus from previous frame (for delta),
                         None for first frame
        cameras: camera name list (default UNIAD_CAM_ORDER)

    Returns:
        img_metas: dict with keys: scene_token, can_bus, lidar2img, intrinsics, img_shape
        canbus_raw: raw can_bus for passing as prev_canbus_raw to next frame
    """
    if cameras is None:
        cameras = UNIAD_CAM_ORDER

    canbus_delta, canbus_raw = build_canbus_bevformer_style(
        info, prev_canbus_raw=prev_canbus_raw)
    l2imgs, intrinsics = build_lidar2img_rescaled(
        info.get('cam_params', {}), cameras=cameras)

    img_shapes = [[TARGET_H, TARGET_W, 3]] * len(cameras)

    img_metas = {
        'scene_token': '062',
        'can_bus': canbus_delta,
        'img_shape': img_shapes,
        'lidar2img': l2imgs,
        'intrinsics': intrinsics,
    }

    return img_metas, canbus_raw


def prepare_images_from_stitched(stitched_frame, cameras=None):
    """Convert a stitched video frame to normalized image tensor.

    Args:
        stitched_frame: (H_full, W_full, 3) BGR uint8 ndarray
        cameras: camera order list

    Returns:
        imgs: (1, N_cams, C, H, W) float32 tensor
        raw_imgs: list of (H, W, 3) uint8 ndarrays
    """
    if cameras is None:
        cameras = UNIAD_CAM_ORDER

    crops = split_frame(stitched_frame, cam_order=cameras, resize=True)

    imgs = []
    raw_imgs = []
    for cam in cameras:
        im = crops[cam]
        raw_imgs.append(im)
        im_norm = mmcv.imnormalize(
            im, IMG_NORM_CFG['mean'], IMG_NORM_CFG['std'],
            IMG_NORM_CFG['to_rgb'])
        im_t = torch.from_numpy(im_norm).permute(2, 0, 1)
        imgs.append(im_t)

    imgs = torch.stack(imgs).unsqueeze(0)
    return imgs, raw_imgs


def build_full_data_dict(stitched_frame, info, prev_canbus_raw=None,
                         cameras=None, device='cuda'):
    """Build complete data dict for UniAD forward pass.

    Args:
        stitched_frame: raw video frame (BGR, 2x3 stitched)
        info: per-frame info dict
        prev_canbus_raw: raw can_bus from previous frame
        cameras: camera order
        device: torch device

    Returns:
        data: dict ready for `model(return_loss=False, rescale=True, **data)`
        canbus_raw: for passing to next frame
    """
    if cameras is None:
        cameras = UNIAD_CAM_ORDER

    img_metas, canbus_raw = build_img_metas_for_frame(
        info, prev_canbus_raw=prev_canbus_raw, cameras=cameras)
    imgs, raw_imgs = prepare_images_from_stitched(
        stitched_frame, cameras=cameras)

    from scipy.spatial.transform import Rotation as SCR
    lidar_rot = np.array([0, 0, 0], dtype=np.float32)
    lidar_rot[2] = info.get('ego_rot', [0, 0, 0])[1]
    OPENCV2LIDAR = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    f2w = np.eye(4)
    f2w[:3, :3] = SCR.from_euler('XYZ', info.get('ego_rot', [0, 0, 0])).as_matrix()
    f2w[:3, 3] = info.get('ego_pos', [0, 0, 0])
    l2g_r_mat = SCR.from_euler('XYZ', lidar_rot).as_matrix()
    l2g_t = OPENCV2LIDAR @ f2w[:3, 3]

    data = {
        'img': imgs.to(device),
        'img_metas': [[img_metas]],
        'l2g_t': torch.tensor(l2g_t, dtype=torch.float32),
        'l2g_r_mat': torch.tensor(l2g_r_mat, dtype=torch.float32),
        'timestamp': info.get('timestamp', 0.0),
        'command': [torch.tensor([info.get('command', 2)]).to(device)],
    }

    return data, canbus_raw
