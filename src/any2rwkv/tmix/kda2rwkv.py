"""Kimi Delta Attention diagonal decay and delta rule to RWKV-7 DPLR."""

import math

import torch
from torch import nn
from transformers.models.rwkv.modeling_rwkv import RwkvAttention

from ..utils.math_ops import least_squares
from ..utils.protocols import ArchitectureSpec, SurgeryState
from .base import TmixSurgeon, initialize_controls


def kda_to_dplr(query, key, value, beta, log_decay):
    """Express S' = D S + β k (v − kᵀ D S) as a WKV7 update."""
    return query, key, value * beta, -(key * log_decay.exp()), key * beta, log_decay


class KDA2RWKVSurgeon(TmixSurgeon[nn.Module, RwkvAttention]):
    """Transfer KDA projections and fit channelwise decay when supplied by the source.

    Sources may expose log_decay(hidden) and beta_logits(hidden) for activation
    calibration. Input-dependent KDA normalization and erase alignment require
    follow-up training and stay visible in the contract.
    """

    def __init__(self, config, *, layer_idx=0):
        self.config = config
        self.layer_idx = layer_idx

    def step0_load_architecture(self, source):
        target = RwkvAttention(self.config, self.layer_idx).to(next(source.parameters()))
        return ArchitectureSpec(type(source), target, getattr(source, "config", None), self.config)

    @torch.no_grad()
    def step1_math_init(self, source, spec, calibration=None):
        target = spec.target
        assigned = initialize_controls(target)
        assigned.difference_update({"a0", "a1", "a2", "w0", "w1", "w2"})
        for src, dst in zip("qkvo", "rkvo", strict=True):
            getattr(target, f"{dst}_proj").weight.copy_(getattr(source, f"{src}_proj").weight)
            assigned.add(f"{dst}_proj.weight")
        target.r_proj.weight.div_(math.sqrt(target.head_size))
        target.k_a.fill_(1)
        if calibration is not None and hasattr(source, "log_decay"):
            hidden = calibration.flatten(0, 1).float()
            decay = source.log_decay(calibration).reshape(-1, target.tmix_hidden_size).float()
            logits = (-decay / self.config.decay_scale).clamp(1e-6, 1 - 1e-6).logit()
            self._fit_decay(target, hidden, logits)
            assigned.update(("w0", "w1", "w2"))
            if hasattr(source, "beta_logits"):
                beta = source.beta_logits(calibration).float().reshape(hidden.shape[0], -1)
                beta = beta.repeat_interleave(target.tmix_hidden_size // beta.shape[-1], -1)
                decay_gain = decay.exp().mean(-1, keepdim=True).clamp_min(1e-6)
                target.a0.copy_(
                    (beta.sigmoid() * decay_gain)
                    .mean(0)
                    .clamp(1e-6, 1 - 1e-6)
                    .logit()
                    .reshape_as(target.a0)
                )
        return SurgeryState(target, assigned)

    @staticmethod
    def _fit_decay(target, hidden, logits):
        rank = min(hidden.shape[-1], target.w1.shape[1])
        # Fit a low-rank affine map, then linearize the canonical tanh near zero.
        centered = hidden - hidden.mean(0)
        coefficient = least_squares(centered, logits - logits.mean(0)).T
        u, _, _ = torch.linalg.svd(coefficient, full_matrices=False)
        target.w1[:, :rank].copy_(u[:, :rank] * 0.1)
        basis = (hidden @ target.w1.float()).tanh()
        fitted = least_squares(torch.cat((torch.ones_like(basis[:, :1]), basis), -1), logits).T
        target.w0.copy_(fitted[0].reshape_as(target.w0))
        target.w2.copy_(fitted[1:])
