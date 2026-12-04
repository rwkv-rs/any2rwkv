"""Manifold-constrained hyper-connections for a pre-norm residual block."""

import torch
from torch import nn

from ..utils.protocols import ArchitectureSpec, SurgeryState
from .base import HyperConnectionSurgeon


def sinkhorn(logits: torch.Tensor, iterations: int = 20) -> torch.Tensor:
    """Project mixing logits to a doubly stochastic matrix."""
    logits = logits.float()
    for _ in range(iterations):
        logits = logits - logits.logsumexp(-1, keepdim=True)
        logits = logits - logits.logsumexp(-2, keepdim=True)
    return logits.exp()


class MHC(nn.Module):
    def __init__(self, block, streams, width):
        super().__init__()
        self.block = block
        self.streams = streams
        self.projection = nn.Linear(streams * width, streams * (streams + 2), bias=False)
        self.residual_logits = nn.Parameter(torch.empty(streams, streams))
        self.pre_logits = nn.Parameter(torch.empty(streams))
        self.post_logits = nn.Parameter(torch.empty(streams))

    def forward(self, residual):
        streams = self.streams
        controls = self.projection(residual.flatten(-2)).float()
        pre, post, mix = controls.split((streams, streams, streams**2), -1)
        pre = (pre + self.pre_logits).softmax(-1).to(residual)
        post = (post + self.post_logits).sigmoid().to(residual) * 2
        mix = sinkhorn(mix.unflatten(-1, (streams, streams)) + self.residual_logits).to(residual)
        update = self.block((residual * pre.unsqueeze(-1)).sum(-2))
        return mix @ residual + post.unsqueeze(-1) * update.unsqueeze(-2)


class MHCSurgeon(HyperConnectionSurgeon[nn.Module, MHC, MHC]):
    def __init__(self, width, *, streams=4):
        self.width = width
        self.streams = streams

    def step0_load_architecture(self, source):
        target = MHC(source, self.streams, self.width)
        parameter = next(source.parameters(), None)
        if parameter is not None:
            target.to(parameter)
        return ArchitectureSpec(type(source), target)

    @torch.no_grad()
    def step1_math_init(self, source, spec, calibration=None):
        target = spec.target
        target.projection.weight.zero_()
        target.pre_logits.zero_()
        target.post_logits.zero_()
        target.residual_logits.copy_(
            torch.eye(self.streams, device=target.residual_logits.device) * 8
        )
        return SurgeryState(target, set(target.state_dict()))
