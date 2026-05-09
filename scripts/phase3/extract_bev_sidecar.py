#!/usr/bin/env python3
"""T7.1: Extract BEV features from frozen UniAD and save as sidecar .pt files.

Runs in the UniAD conda environment. For each episode:
  1. Load infos.pkl + video.mp4
  2. Per-frame: build img_metas (using TCB converter B+C), split video, run get_bevs()
  3. Mean-pool bev_embed -> bev_pooled (T, 256)
  4. Save to cache/bev_pooled_sidecar/uniad/{scenario}.pt

Usage:
    python scripts/phase3/extract_bev_sidecar.py \
        --split train --start 0 --end 100
"""

import argparse
import os
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UNIAD_ROOT = PROJECT_ROOT / 'links' / 'ad_clients' / 'UniAD_SIM'

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(UNIAD_ROOT))

import mmcv
from mmcv import Config
from mmdet3d.models import build_model
from mmcv.runner import load_checkpoint
from mmcv.parallel import MMDataParallel

from posttrain.utils.canbus_bridge import (
    build_canbus_bevformer_style,
    build_lidar2img_rescaled,
)
from posttrain.utils.video_split import (
    UNIAD_CAM_ORDER, split_frame, decode_video_frames,
    TARGET_H, TARGET_W,
)

IMG_NORM_CFG = {
    'mean': np.array([103.530, 116.280, 123.675]),
    'std': np.array([1.0, 1.0, 1.0]),
    'to_rgb': False,
}

UNIAD_CONFIG = str(UNIAD_ROOT / 'projects' / 'configs' / 'stage2_e2e' / 'base_e2e.py')
UNIAD_CKPT = str(UNIAD_ROOT / 'ckpts' / 'uniad_base_e2e.pth')


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--split', type=str, default='train',
                   choices=['train', 'val'])
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--end', type=int, default=-1)
    p.add_argument('--config', type=str, default=UNIAD_CONFIG)
    p.add_argument('--checkpoint', type=str, default=UNIAD_CKPT)
    p.add_argument('--out_dir', type=str,
                   default=str(PROJECT_ROOT / 'cache' / 'bev_pooled_sidecar' / 'uniad'))
    return p.parse_args()


def load_uniad_model(config_path, ckpt_path):
    """Load frozen UniAD model for BEV extraction only."""
    import importlib

    cfg = Config.fromfile(config_path)
    if cfg.get('custom_imports', None):
        from mmcv.utils import import_modules_from_strings
        import_modules_from_strings(**cfg['custom_imports'])
    if hasattr(cfg, 'plugin') and cfg.plugin:
        if hasattr(cfg, 'plugin_dir'):
            plugin_dir = cfg.plugin_dir
            _module_dir = os.path.dirname(plugin_dir).split('/')
            _module_path = '.'.join(_module_dir)
            importlib.import_module(_module_path)

    cfg.model.train_cfg = None
    cfg.model.pretrained = None
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    checkpoint = load_checkpoint(model, ckpt_path, map_location='cpu')
    model = MMDataParallel(model, device_ids=[0]).eval()
    return model


def build_frame_data(stitched_frame, info, prev_canbus_raw, cameras):
    """Build data dict for a single frame."""
    canbus_delta, canbus_raw = build_canbus_bevformer_style(
        info, prev_canbus_raw=prev_canbus_raw)
    l2imgs, intrinsics = build_lidar2img_rescaled(
        info.get('cam_params', {}), cameras=cameras)

    crops = split_frame(stitched_frame, cam_order=cameras, resize=True)
    imgs = []
    for cam in cameras:
        im = crops[cam]
        im_norm = mmcv.imnormalize(
            im, IMG_NORM_CFG['mean'], IMG_NORM_CFG['std'],
            IMG_NORM_CFG['to_rgb'])
        imgs.append(torch.from_numpy(im_norm).permute(2, 0, 1))
    imgs = torch.stack(imgs).unsqueeze(0).cuda()

    img_metas = {
        'scene_token': '062',
        'can_bus': canbus_delta,
        'img_shape': [[TARGET_H, TARGET_W, 3]] * len(cameras),
        'lidar2img': l2imgs,
        'intrinsics': intrinsics,
    }

    return imgs, [img_metas], canbus_raw


def extract_episode_bev(model, video_path, infos, cameras):
    """Extract bev_pooled for one episode.

    Returns:
        bev_pooled: (T, 256) tensor
    """
    video_frames = decode_video_frames(str(video_path))
    T = min(len(video_frames), len(infos))
    if T == 0:
        return None

    bev_pooled_list = []
    prev_canbus_raw = None
    prev_bev = None

    model_inner = model.module if hasattr(model, 'module') else model
    model_inner.prev_frame_info = {
        'prev_bev': None,
        'scene_token': None,
        'prev_pos': 0,
        'prev_angle': 0,
    }

    for t in range(T):
        info = infos[t] if t < len(infos) else infos[-1]
        imgs, img_metas, canbus_raw = build_frame_data(
            video_frames[t], info, prev_canbus_raw, cameras)

        with torch.no_grad():
            bev_embed, bev_pos = model_inner.get_bevs(
                imgs, img_metas, prev_bev=prev_bev)

        pooled = bev_embed.mean(dim=0).squeeze(0)
        bev_pooled_list.append(pooled.cpu())

        prev_bev = bev_embed
        prev_canbus_raw = canbus_raw

    return torch.stack(bev_pooled_list)


def find_episode_data(scenario_name, sim_roots):
    """Find video.mp4 and infos.pkl for a scenario across sim output dirs.

    Data layout:
      Standard:  {root}/{scenario}/infos.pkl  +  {root}/{scenario}/uniad/video.mp4
      Iteropt:   {root}/{scene}/{scenario}/{iter_XX}/infos.pkl
                                            {iter_XX}/uniad/video.mp4
    """
    for root in sim_roots:
        candidate = root / scenario_name
        if candidate.is_dir():
            infos = candidate / 'infos.pkl'
            video = candidate / 'uniad' / 'video.mp4'
            if infos.exists() and video.exists():
                return video, infos
        for scene_dir in root.iterdir():
            if not scene_dir.is_dir():
                continue
            candidate = scene_dir / scenario_name
            if not candidate.is_dir():
                continue
            for iter_dir in sorted(candidate.iterdir(), reverse=True):
                if not iter_dir.is_dir():
                    continue
                infos = iter_dir / 'infos.pkl'
                video = iter_dir / 'uniad' / 'video.mp4'
                if infos.exists() and video.exists():
                    return video, infos
    return None, None


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    try:
        import pandas as pd
        mi = pd.read_parquet(str(PROJECT_ROOT / 'cache' / 'meta_index.parquet'))
        episodes = mi[(mi['ad_model'] == 'uniad') &
                      (mi['split'] == args.split)].reset_index(drop=True)
        episode_list = [
            {'scenario': row['scenario']} for _, row in episodes.iterrows()
        ]
    except Exception as e:
        print(f"Parquet read failed ({e}), using split_manifest + cache scan")
        import json
        manifest_path = PROJECT_ROOT / 'cache' / 'split_manifest.json'
        split_scenes = set()
        if manifest_path.exists():
            with open(manifest_path) as f:
                sm = json.load(f)
            split_scenes = set(sm.get(f'{args.split}_scenes', []))
            print(f"  Split '{args.split}' has {len(split_scenes)} scenes")

        _cache_dir = PROJECT_ROOT / 'cache' / 'frames' / 'uniad'
        episode_list = []
        for pt_file in sorted(_cache_dir.glob("*.pt")):
            scenario = pt_file.stem
            if split_scenes:
                scene_id = '_'.join(scenario.split('_')[:1])
                if not any(scenario.startswith(s) for s in split_scenes):
                    continue
            episode_list.append({'scenario': scenario})

    end = args.end if args.end > 0 else len(episode_list)
    episode_list = episode_list[args.start:end]
    print(f"Processing {len(episode_list)} episodes ({args.split} split, "
          f"indices {args.start}:{end})")

    sim_roots = [
        PROJECT_ROOT / 'links' / 'outputs' / 'simulation' / 'uniad',
        PROJECT_ROOT / 'links' / 'outputs' / 'simulation' / 'iteropt_baseline_uniad',
    ]

    print("Loading UniAD model...")
    model = load_uniad_model(args.config, args.checkpoint)
    print("Model loaded.")

    cameras = UNIAD_CAM_ORDER
    extracted = 0
    skipped = 0

    for i, ep_info in enumerate(episode_list):
        scenario = ep_info['scenario']
        out_path = Path(args.out_dir) / f"{scenario}.pt"
        if out_path.exists():
            skipped += 1
            continue

        video_path, infos_path = find_episode_data(scenario, sim_roots)
        if video_path is None:
            print(f"  [{i}] SKIP {scenario}: no video/infos")
            skipped += 1
            continue

        with open(infos_path, 'rb') as f:
            infos = pickle.load(f)

        t0 = time.time()
        bev_pooled = extract_episode_bev(model, video_path, infos, cameras)
        elapsed = time.time() - t0

        if bev_pooled is not None:
            torch.save({'bev_pooled': bev_pooled, 'scenario': scenario},
                       out_path)
            extracted += 1
            if extracted % 10 == 0 or i < 5:
                print(f"  [{i}] {scenario}: bev_pooled {bev_pooled.shape} "
                      f"({elapsed:.1f}s)")
        else:
            print(f"  [{i}] {scenario}: empty (no frames)")
            skipped += 1

    print(f"\nDone. Extracted: {extracted}, Skipped: {skipped}")


if __name__ == '__main__':
    main()
