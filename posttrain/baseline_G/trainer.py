"""Phase 1: G-revised baseline — lightweight planning model and training logic.

Since Phase 0 cache does not include BEV features (bev_pooled=None),
Phase 1 uses a standalone planning MLP that takes can_bus + ego_state + command
as input. The reg_branch architecture matches UniAD's PlanningHeadSingleMode
for potential weight transfer.

This is a SMOKE-TEST baseline (E3), not the main innovation.
"""

import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger(__name__)

PLANNING_STEPS = 6
EMBED_DIMS = 256


class Phase1PlanningModel(nn.Module):
    """Lightweight planning model for Phase 1 G-revised baseline.

    Architecture:
        input_proj: (can_bus[18] + ego_state[10]) → embed_dims
        navi_embed: command(3) → embed_dims
        fuser: concat(input_feat, navi_feat) → embed_dims
        reg_branch: embed_dims → planning_steps * 2  (matches UniAD)
    """

    def __init__(self, embed_dims=EMBED_DIMS, planning_steps=PLANNING_STEPS):
        super().__init__()
        self.embed_dims = embed_dims
        self.planning_steps = planning_steps

        input_dim = 18 + 10  # can_bus + ego_state
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, embed_dims),
            nn.LayerNorm(embed_dims),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(inplace=True),
        )
        self.navi_embed = nn.Embedding(3, embed_dims)
        self.fuser = nn.Sequential(
            nn.Linear(embed_dims * 2, embed_dims),
            nn.LayerNorm(embed_dims),
            nn.ReLU(inplace=True),
        )
        self.reg_branch = nn.Sequential(
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(),
            nn.Linear(embed_dims, planning_steps * 2),
        )

    def forward(self, can_bus, ego_state, command):
        """
        Args:
            can_bus:   (B, 18)
            ego_state: (B, 10)
            command:   (B,) LongTensor in {0, 1, 2}
        Returns:
            traj: (B, planning_steps, 2) cumulative trajectory in ego frame
        """
        feat = self.input_proj(torch.cat([can_bus, ego_state], dim=-1))
        navi = self.navi_embed(command.clamp(0, 2))
        fused = self.fuser(torch.cat([feat, navi], dim=-1))
        raw = self.reg_branch(fused)
        traj = raw.view(-1, self.planning_steps, 2)
        traj = torch.cumsum(traj, dim=1)
        return traj

    def load_uniad_planning_weights(self, ckpt_path):
        """Attempt to transfer compatible weights from UniAD checkpoint."""
        try:
            state = torch.load(ckpt_path, map_location='cpu', weights_only=False)
            if 'state_dict' in state:
                state = state['state_dict']

            prefixes = ['planning_head.', 'pts_bbox_head.planning_head.']
            loaded = []
            for our_name, our_param in self.named_parameters():
                for prefix in prefixes:
                    ckpt_key = prefix + our_name
                    if ckpt_key in state and state[ckpt_key].shape == our_param.shape:
                        our_param.data.copy_(state[ckpt_key])
                        loaded.append(our_name)
                        break

            log.info("Loaded %d/%d params from UniAD checkpoint: %s",
                     len(loaded), len(list(self.parameters())), loaded)
            return loaded
        except Exception as e:
            log.warning("Failed to load UniAD weights: %s", e)
            return []


def traj2control(traj, dt=0.5):
    """Approximate (accel, steer_rate) from predicted trajectory.

    Args:
        traj: (B, T, 2) ego-frame trajectory (x=forward, y=lateral)
        dt: timestep interval
    Returns:
        ctrl: (B, 2) — (forward_accel, approx_steer_rate)
    """
    if traj.shape[1] < 3:
        return torch.zeros(traj.shape[0], 2, device=traj.device, dtype=traj.dtype)

    vel = (traj[:, 1:] - traj[:, :-1]) / dt
    accel = (vel[:, 1:] - vel[:, :-1]) / dt

    forward_accel = accel[:, 0, 0]
    forward_vel = vel[:, 0, 0].clamp(min=0.1)
    steer_rate = accel[:, 0, 1] / forward_vel

    return torch.stack([forward_accel, steer_rate], dim=-1)


class Phase1Criterion(nn.Module):
    """Weighted loss for Phase 1 G-revised training.

    loss = weight * SmoothL1(pred_traj, label_traj)
         + 0.1 * SmoothL1(pred_ctrl, actual_ctrl)
    """

    def __init__(self, ctrl_weight=0.1):
        super().__init__()
        self.ctrl_weight = ctrl_weight

    def forward(self, pred_traj, label_traj, weight, actual_ctrl):
        """
        Args:
            pred_traj:   (B, 6, 2)
            label_traj:  (B, 6, 2)
            weight:      (B,)
            actual_ctrl: (B, 2) — (accel, steer_rate) at t+1
        Returns:
            total_loss, loss_dict
        """
        per_sample_traj = F.smooth_l1_loss(
            pred_traj, label_traj, reduction='none').mean(dim=(1, 2))
        loss_traj = (per_sample_traj * weight).mean()

        pred_ctrl = traj2control(pred_traj)
        loss_ctrl = F.smooth_l1_loss(pred_ctrl, actual_ctrl)

        total = loss_traj + self.ctrl_weight * loss_ctrl

        return total, {
            'loss_traj': loss_traj.item(),
            'loss_ctrl': loss_ctrl.item(),
            'loss_total': total.item(),
            'weight_mean': weight.mean().item(),
        }
