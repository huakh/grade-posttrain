"""Split 2x3 stitched video into 6 camera views.

Video layout from closed_loop_runner.save_episode():
  Row 1: CAM_FRONT_LEFT | CAM_FRONT | CAM_FRONT_RIGHT
  Row 2: CAM_BACK_RIGHT | CAM_BACK  | CAM_BACK_LEFT

UniAD camera order:
  CAM_FRONT, CAM_FRONT_RIGHT, CAM_FRONT_LEFT,
  CAM_BACK,  CAM_BACK_LEFT,   CAM_BACK_RIGHT
"""

import cv2
import numpy as np

GRID_LAYOUT = {
    'CAM_FRONT_LEFT':  (0, 0),
    'CAM_FRONT':       (0, 1),
    'CAM_FRONT_RIGHT': (0, 2),
    'CAM_BACK_RIGHT':  (1, 0),
    'CAM_BACK':        (1, 1),
    'CAM_BACK_LEFT':   (1, 2),
}

UNIAD_CAM_ORDER = [
    'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT',
    'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT',
]

TARGET_W, TARGET_H = 1600, 900


def split_frame(stitched, cam_order=None, resize=True):
    """Split a 2x3 stitched frame into individual camera views.

    Args:
        stitched: (H_full, W_full, 3) ndarray
        cam_order: list of camera names; defaults to UNIAD_CAM_ORDER
        resize: whether to resize each crop to (TARGET_W, TARGET_H)

    Returns:
        dict mapping camera_name -> (H, W, 3) ndarray
    """
    if cam_order is None:
        cam_order = UNIAD_CAM_ORDER

    h_full, w_full = stitched.shape[:2]
    cam_h = h_full // 2
    cam_w = w_full // 3

    crops = {}
    for cam_name, (row, col) in GRID_LAYOUT.items():
        y0 = row * cam_h
        x0 = col * cam_w
        crop = stitched[y0:y0 + cam_h, x0:x0 + cam_w]
        if resize:
            crop = cv2.resize(crop, (TARGET_W, TARGET_H))
        crops[cam_name] = crop

    return {cam: crops[cam] for cam in cam_order if cam in crops}


def decode_video_frames(video_path, max_frames=None):
    """Decode video into list of raw stitched frames.

    Returns:
        list of (H, W, 3) uint8 ndarrays (BGR)
    """
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
        if max_frames and len(frames) >= max_frames:
            break
    cap.release()
    return frames


def split_video(video_path, cam_order=None, resize=True, max_frames=None):
    """Split entire video into per-camera frame lists.

    Returns:
        dict[cam_name] -> list of (H, W, 3) ndarrays, length = T
    Also returns T (number of frames).
    """
    raw_frames = decode_video_frames(video_path, max_frames)
    T = len(raw_frames)
    if T == 0:
        return {}, 0

    if cam_order is None:
        cam_order = UNIAD_CAM_ORDER

    per_cam = {cam: [] for cam in cam_order}
    for frame in raw_frames:
        crops = split_frame(frame, cam_order=cam_order, resize=resize)
        for cam in cam_order:
            per_cam[cam].append(crops[cam])

    return per_cam, T


def get_frame_cameras(video_path, frame_idx, cam_order=None, resize=True):
    """Get camera views for a single frame (seek-based, memory efficient).

    Returns:
        dict[cam_name] -> (H, W, 3) ndarray, or None if frame_idx out of range
    """
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return None
    return split_frame(frame, cam_order=cam_order, resize=resize)
