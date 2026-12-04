"""Replace sparse routing with causal grouped-query attention."""

import copy

import torch
from torch import nn

from ..utils.math_ops import least_squares
from ..utils.metrics import ErrorReport
from ..utils.protocols import ArchitectureSpec, BlockSurgeon, SurgeryState, fit_outputs
from .gqa2rwkv import _exact, _parts, _rotary_embedding, exact_gqa_attention


class DenseGQA(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.config = source.config
        self.layer_idx = source.layer_idx
        self.head_dim = source.head_dim
        self.scaling = source.scaling
        for name in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"):
            if hasattr(source, name):
                setattr(self, name, copy.deepcopy(getattr(source, name)))

    def forward(self, hidden):
        return exact_gqa_attention(self, hidden)


def _teacher(source, hidden):
    value = source(hidden)
    return value[0] if isinstance(value, tuple) else value


class QSA2GQASurgeon(BlockSurgeon[nn.Module, DenseGQA, DenseGQA]):
    """Accept sparse modules exposing GQA projections and a hidden-to-hidden forward."""

    def step0_load_architecture(self, source):
        target = DenseGQA(source)
        return ArchitectureSpec(type(source), target, source.config, target.config)

    def step1_math_init(self, source, spec, calibration=None):
        target = spec.target
        return SurgeryState(target, set(target.state_dict()))

    def step2_intra_block_distill(self, state, source, batch_iter=None, *, steps=4, **kwargs):
        if batch_iter is not None:
            batches = (batch_iter,) if isinstance(batch_iter, torch.Tensor) else batch_iter
            with torch.no_grad():
                pairs = [(x, _teacher(source, x)) for x in batches]
            fit_outputs(state.module, pairs, state.module, steps=steps)
        return state

    @torch.no_grad()
    def step3_absorb_error(self, state, source, calibration=None, **kwargs):
        if calibration is None:
            return state
        target = state.module
        rotary = _rotary_embedding(target)
        if rotary is not None:
            rotary.to(calibration.device)
        *_, q, k, v, gate = _parts(target, calibration, rotary)
        features = _exact(q, k, v, scaling=target.scaling).transpose(1, 2).flatten(-2)
        if gate is not None:
            features = features * gate
        error = _teacher(source, calibration) - target(calibration)
        correction = least_squares(features.flatten(0, 1), error.flatten(0, 1))
        target.o_proj.weight.add_(correction.to(target.o_proj.weight))
        return state

    @torch.no_grad()
    def step5_collect_metrics(self, source, candidate, calibration=None, **kwargs):
        if calibration is None:
            return ErrorReport("final")
        stage = "audit" if candidate is None else "final"
        candidate = DenseGQA(source) if candidate is None else candidate
        return ErrorReport.from_tensors(
            stage, candidate(calibration), _teacher(source, calibration)
        )
