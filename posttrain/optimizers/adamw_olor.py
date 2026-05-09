"""AdamW-OLOR: AdamW with OLOR weight rollback and layer-wise penalty.

Combines AdamW's decoupled weight decay with OLOR's weight rollback toward
pretrained weights (theta_0). Non-pretrained parameter groups fall back to
standard AdamW behaviour.

Reference:
    Huang et al., "One Step Learning, One Step Review", AAAI 2024.
    https://github.com/rainbow-xiao/OLOR-AAAI-2024
"""

import math

import torch
from torch.optim import Optimizer


class AdamWOLOR(Optimizer):
    """AdamW optimizer augmented with OLOR weight rollback.

    For parameter groups with ``pretrained=True``, a per-parameter discrepancy
    tensor tracks cumulative deviation from the pretrained initialisation. At
    each step the update is partially rolled back toward those weights via
    a layer-wise penalty:

        back_level_i = back_level_min
            + (1 - i / n) ** back_pow * (back_level_max - back_level_min)

    where *i* is the parameter's layer index (assigned automatically in
    registration order) and *n* is the total number of pretrained parameters.

    For groups with ``pretrained=False`` (or absent), the optimiser behaves
    identically to :class:`torch.optim.AdamW`.

    Args:
        params: Iterable of parameters or parameter-group dicts.
        lr: Learning rate (default: 1e-5).
        betas: Coefficients for running averages (default: (0.9, 0.999)).
        eps: Term added to denominator for numerical stability (default: 1e-8).
        weight_decay: Decoupled weight-decay coefficient (default: 0.01).
        back_level_max: Maximum rollback level (shallow layers). Should be
            pre-scaled by ``1/lr`` before passing (default: 0).
        back_level_min: Minimum rollback level (deep layers) (default: 0).
        back_pow: Power exponent for layer-wise penalty decay (default: 2).
    """

    def __init__(
        self,
        params,
        lr: float = 1e-5,
        betas: tuple = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        back_level_max: float = 0.0,
        back_level_min: float = 0.0,
        back_pow: float = 2.0,
    ):
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            back_level_max=back_level_max,
            back_level_min=back_level_min,
            back_pow=back_pow,
            pretrained=False,
        )
        super().__init__(params, defaults)
        self._init_olor_state()

    # ------------------------------------------------------------------
    # Initialisation helpers
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _init_olor_state(self):
        """Assign layer indices and allocate discrepancy buffers."""
        for group in self.param_groups:
            if not group.get('pretrained', False):
                continue
            num_params = sum(1 for p in group['params'])
            group['_num_layers'] = max(num_params - 1, 1)
            for idx, p in enumerate(group['params']):
                state = self.state[p]
                state['D_value'] = torch.zeros_like(p)
                state['p_index'] = idx

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------

    @torch.no_grad()
    def step(self, closure=None):
        """Perform a single optimisation step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group['betas']
            lr = group['lr']
            wd = group['weight_decay']
            eps = group['eps']
            pretrained = group.get('pretrained', False)

            if 'step' not in group:
                group['step'] = 0
            group['step'] += 1
            t = group['step']

            bias_c1 = 1.0 - beta1 ** t
            bias_c2 = 1.0 - beta2 ** t

            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad

                state = self.state[p]

                if 'exp_avg' not in state:
                    state['exp_avg'] = torch.zeros_like(p)
                    state['exp_avg_sq'] = torch.zeros_like(p)

                exp_avg = state['exp_avg']
                exp_avg_sq = state['exp_avg_sq']

                # Moment updates
                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                # Bias-corrected update direction
                denom = (exp_avg_sq.sqrt() / math.sqrt(bias_c2)).add_(eps)
                update = (exp_avg / bias_c1).div_(denom)

                # AdamW decoupled weight decay
                if wd != 0.0:
                    p.add_(p, alpha=-lr * wd)

                if pretrained and 'D_value' in state:
                    d_val = state['D_value']
                    n_layers = group['_num_layers']
                    bl_max = group['back_level_max']
                    bl_min = group['back_level_min']
                    bp = group['back_pow']
                    p_idx = state['p_index']

                    ratio = p_idx / (n_layers + eps)
                    back_level = bl_min + ((1.0 - ratio) ** bp) * (bl_max - bl_min)

                    update.mul_(1.0 - lr * back_level)
                    update.add_(d_val, alpha=back_level)
                    p.add_(update, alpha=-lr)
                    d_val.add_(update, alpha=-lr)
                else:
                    p.add_(update, alpha=-lr)

        return loss
