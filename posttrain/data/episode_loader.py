"""Episode data loader — reads data.pkl / infos.pkl / eval.json from disk.

Provides a unified interface for Phase 0 audit, cache building, and
downstream dataset construction.
"""

import json
import os
import pickle
import re
from pathlib import Path


def load_data_pkl(episode_dir):
    """Load data.pkl and return the frames list."""
    path = os.path.join(episode_dir, 'data.pkl')
    with open(path, 'rb') as f:
        data = pickle.load(f)
    if isinstance(data, list) and len(data) > 0:
        return data[0].get('frames', [])
    if isinstance(data, dict):
        return data.get('frames', [])
    return []


def load_infos_pkl(episode_dir):
    """Load infos.pkl and return the list of per-frame info dicts."""
    path = os.path.join(episode_dir, 'infos.pkl')
    with open(path, 'rb') as f:
        return pickle.load(f)


def load_eval_json(episode_dir):
    """Load eval.json and return the full eval dict."""
    path = os.path.join(episode_dir, 'eval.json')
    with open(path) as f:
        return json.load(f)


def load_episode(episode_dir):
    """Load all three files. Returns (frames, infos, eval_data)."""
    frames = load_data_pkl(episode_dir)
    infos = load_infos_pkl(episode_dir)
    eval_data = load_eval_json(episode_dir)
    return frames, infos, eval_data


def extract_scene_id(dirname):
    """Extract scene-XXXX from episode directory name."""
    m = re.match(r'(scene-\d+)', dirname)
    return m.group(1) if m else None


def get_episode_metadata(episode_dir, dirname=None):
    """Extract quick metadata without loading heavy pickle files."""
    if dirname is None:
        dirname = os.path.basename(episode_dir)

    meta = {
        'dirname': dirname,
        'scene_id': extract_scene_id(dirname),
        'has_data': os.path.exists(os.path.join(episode_dir, 'data.pkl')),
        'has_infos': os.path.exists(os.path.join(episode_dir, 'infos.pkl')),
        'has_eval': os.path.exists(os.path.join(episode_dir, 'eval.json')),
        'has_video': os.path.exists(os.path.join(episode_dir, 'video.mp4')),
        'has_scene_ply': os.path.exists(os.path.join(episode_dir, 'scene.ply')),
        'has_ground_ply': os.path.exists(os.path.join(episode_dir, 'ground.ply')),
    }
    return meta
