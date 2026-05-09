"""
HugsimCloseloopRunner — Phase 0 基建重构。

从 HUGSIM/closed_loop.py 重构为可复入的类接口 (reset/step/close)，
暴露 reward_components + shield 日志 + raw_plan_dump hook。
"""

import os
import sys
import math
import pickle
import json
import numpy as np
import gymnasium

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'links'))

import hugsim_env  # noqa: F401  gymnasium env registration
from sim.utils.sim_utils import traj2control, traj_transform_to_global
from sim.utils.launch_ad import launch, check_alive
from omegaconf import OmegaConf


class HugsimCloseloopRunner:
    """Reentrant wrapper over HUGSim gymnasium environment.

    Supports three ego modes:
      - 'ad':  read plan_traj from AD client via named pipe
      - 'idm': use built-in IDM planner (agent_controller)
      - 'inject': caller provides plan_traj directly via step()
    """

    def __init__(self, cfg, output_dir, ad_path=None, cuda_id='0',
                 raw_dump_enabled=False):
        self.cfg = cfg
        output_dir = os.path.abspath(output_dir)
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        self.env = gymnasium.make('hugsim_env/HUGSim-v0', cfg=cfg, output=output_dir)
        self.ad_process = None
        if ad_path is not None:
            self.ad_process = launch(ad_path, str(cuda_id), output_dir)

        self._obs = None
        self._info = None
        self._step_count = 0
        self._done = False
        self._shield_log = []
        self._save_data = {'type': 'closeloop', 'frames': []}
        self._observations = []
        self._infos_save = []

        self._raw_dump_enabled = raw_dump_enabled
        if raw_dump_enabled:
            self._raw_dump_dir = os.path.join(output_dir, '_raw_plan_dump')
            os.makedirs(self._raw_dump_dir, exist_ok=True)

        self._obs_pipe = os.path.join(output_dir, 'obs_pipe')
        self._plan_pipe = os.path.join(output_dir, 'plan_pipe')
        if ad_path is not None:
            if not os.path.exists(self._obs_pipe):
                os.mkfifo(self._obs_pipe)
            if not os.path.exists(self._plan_pipe):
                os.mkfifo(self._plan_pipe)

    def reset(self):
        """Reset environment. Returns (obs, info)."""
        self._obs, self._info = self.env.reset()
        self._step_count = 0
        self._done = False
        self._shield_log = []
        self._save_data = {'type': 'closeloop', 'frames': []}
        self._observations = []
        self._infos_save = []
        return self._obs, self._info

    def step(self, plan_traj=None):
        """Execute one simulation step.

        Args:
            plan_traj: ndarray (6,2) in ego/LiDAR frame, or None to read from AD pipe.

        Returns:
            (obs, reward_components, terminated, truncated, info)
        """
        if self._done:
            raise RuntimeError("Episode already done. Call reset() first.")

        self._observations.append(self._obs['rgb'])
        self._infos_save.append(self._info)

        if plan_traj is None and self.ad_process is not None:
            plan_traj = self._read_plan_from_ad()

        if plan_traj is None:
            self._done = True
            return self._obs, {}, True, False, self._info

        if self._raw_dump_enabled:
            dump_path = os.path.join(self._raw_dump_dir,
                                     f'{self._step_count:04d}.pkl')
            if hasattr(plan_traj, 'detach'):
                dump_arr = plan_traj.detach().cpu().numpy().copy()
            else:
                dump_arr = np.array(plan_traj).copy()
            with open(dump_path, 'wb') as f:
                pickle.dump(dump_arr, f)

        acc, steer_rate = traj2control(plan_traj, self._info)
        action = {'acc': acc, 'steer_rate': steer_rate}
        obs, reward, terminated, truncated, info = self.env.step(action)

        reward_components = self._extract_reward_components(info)

        shield_correction = info.get('shield_correction', None)
        self._shield_log.append(shield_correction)
        if shield_correction is not None:
            info['shield_corrected_traj_6x2'] = shield_correction.get(
                'corrected_traj', None)
            info['shield_corrected_flag'] = True
        else:
            info['shield_corrected_flag'] = False

        imu_plan_traj = plan_traj[:, [1, 0]]
        imu_plan_traj[:, 1] *= -1
        global_traj = traj_transform_to_global(imu_plan_traj, info['ego_box'])
        self._save_data['frames'].append({
            'time_stamp': info['timestamp'],
            'is_key_frame': True,
            'ego_box': info['ego_box'],
            'obj_boxes': info['obj_boxes'],
            'obj_names': ['car' for _ in info['obj_boxes']],
            'planned_traj': {'traj': global_traj, 'timestep': 0.5},
            'collision': info['collision'],
            'rc': info['rc'],
        })

        self._step_count += 1
        self._done = terminated or truncated or self._step_count > 400
        self._obs = obs
        self._info = info

        return obs, reward_components, terminated, truncated, info

    def _read_plan_from_ad(self):
        """Read plan trajectory from AD client via named pipe."""
        with open(self._obs_pipe, "wb") as pipe:
            pipe.write(pickle.dumps((self._obs, self._info)))
        with open(self._plan_pipe, "rb") as pipe:
            plan_traj = pickle.loads(pipe.read())
        if plan_traj is None or isinstance(plan_traj, str):
            return None
        return plan_traj

    @staticmethod
    def _extract_reward_components(info):
        """Extract per-step reward components from env info.

        If the env already provides reward_components, pass through.
        Otherwise construct from available fields.
        """
        if 'reward_components' in info:
            return info['reward_components']
        return {
            'collision': info.get('collision', False),
            'rc': info.get('rc', 0.0),
        }

    def save_episode(self):
        """Persist episode data to disk (data.pkl, infos.pkl, eval.json, video.mp4)."""
        import open3d as o3d
        from moviepy import ImageSequenceClip
        from sim.utils.score_calculator import hugsim_evaluate

        with open(os.path.join(self.output_dir, 'data.pkl'), 'wb') as wf:
            pickle.dump([self._save_data], wf)

        with open(os.path.join(self.output_dir, 'infos.pkl'), 'wb') as wf:
            pickle.dump(self._infos_save, wf)

        frames = []
        for obs_rgb in self._observations:
            row1 = np.concatenate(
                [obs_rgb['CAM_FRONT_LEFT'], obs_rgb['CAM_FRONT'],
                 obs_rgb['CAM_FRONT_RIGHT']], axis=1)
            row2 = np.concatenate(
                [obs_rgb['CAM_BACK_RIGHT'], obs_rgb['CAM_BACK'],
                 obs_rgb['CAM_BACK_LEFT']], axis=1)
            frames.append(np.concatenate([row1, row2], axis=0))
        if frames:
            clip = ImageSequenceClip(frames, fps=4)
            clip.write_videofile(os.path.join(self.output_dir, 'video.mp4'))

        ground_ply = os.path.join(self.output_dir, 'ground.ply')
        scene_ply = os.path.join(self.output_dir, 'scene.ply')
        if os.path.exists(ground_ply) and os.path.exists(scene_ply):
            ground_xyz = np.asarray(
                o3d.io.read_point_cloud(ground_ply).points)
            scene_xyz = np.asarray(
                o3d.io.read_point_cloud(scene_ply).points)
            results = hugsim_evaluate([self._save_data], ground_xyz, scene_xyz)
            with open(os.path.join(self.output_dir, 'eval.json'), 'w') as f:
                json.dump(results, f)

    def save_shield_log(self):
        """Persist shield correction log for G-revised / A label source."""
        log_path = os.path.join(self.output_dir, 'shield_log.json')
        serializable = []
        for entry in self._shield_log:
            if entry is None:
                serializable.append(None)
            else:
                serializable.append({
                    k: v.tolist() if hasattr(v, 'tolist') else v
                    for k, v in entry.items()
                })
        with open(log_path, 'w') as f:
            json.dump(serializable, f)

    def close(self):
        """Clean up resources."""
        if self.ad_process is not None:
            with open(self._obs_pipe, "wb") as pipe:
                pipe.write(pickle.dumps('Done'))
            check_alive(self.ad_process, tolerant=30)
            self.ad_process = None
        self.env.close()

    @property
    def is_done(self):
        return self._done

    @property
    def shield_log(self):
        return self._shield_log

    @property
    def step_count(self):
        return self._step_count
