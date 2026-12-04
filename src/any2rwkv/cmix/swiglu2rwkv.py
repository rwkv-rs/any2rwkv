"""SwiGLU to RWKV-7 ChannelMix."""

import torch
from torch import nn
from transformers.models.rwkv.modeling_rwkv import RwkvFeedForward

from ..utils.math_ops import least_squares
from ..utils.metrics import ErrorReport
from ..utils.protocols import ArchitectureSpec, SurgeryState, fit_outputs
from .base import CmixSurgeon


class SwiGLU2RWKVSurgeon(CmixSurgeon[nn.Module, RwkvFeedForward, RwkvFeedForward]):
    def __init__(self, config, *, layer_idx=0):
        self.config = config
        self.layer_idx = layer_idx

    def step0_load_architecture(self, source):
        target = RwkvFeedForward(self.config, self.layer_idx).to(source.gate_proj.weight)
        return ArchitectureSpec(type(source), target, getattr(source, "config", None), self.config)

    @torch.no_grad()
    def step1_math_init(self, source, spec, calibration=None):
        target = spec.target
        target.x_k.zero_()
        width = min(target.key.out_features, source.gate_proj.out_features)
        target.key.weight.zero_()
        target.value.weight.zero_()
        target.key.weight[:width].copy_(source.gate_proj.weight[:width])
        target.value.weight[:, :width].copy_(source.down_proj.weight[:, :width])
        assigned = {"x_k", "key.weight"}
        if calibration is not None:
            features = target.key(calibration).relu().square().flatten(0, 1)
            target.value.weight.copy_(least_squares(features, source(calibration).flatten(0, 1)))
            assigned.add("value.weight")
        return SurgeryState(target, assigned)

    def step2_intra_block_distill(self, state, source, batch_iter=None, *, steps=4, **kwargs):
        if batch_iter is not None:
            batches = (batch_iter,) if isinstance(batch_iter, torch.Tensor) else tuple(batch_iter)
            with torch.no_grad():
                pairs = [(x, source(x)) for x in batches]
            fit_outputs(state.module, pairs, lambda x: self._forward(state.module, x), steps=steps)
            if pairs and steps:
                state.assigned_keys.update(state.module.state_dict())
        return state

    @staticmethod
    def _forward(candidate, hidden):
        return candidate(hidden, use_unfused_projections=True)[0]

    @torch.no_grad()
    def step5_collect_metrics(self, source, candidate, calibration=None, **kwargs):
        if candidate is None or calibration is None:
            return ErrorReport("audit" if candidate is None else "final")
        return ErrorReport.from_tensors(
            "final", self._forward(candidate, calibration), source(calibration)
        )
