"""Depth attention over completed residual blocks and the current partial block."""

import torch
from torch import nn

from ..utils.protocols import ArchitectureSpec, SurgeryState
from .base import HyperConnectionSurgeon


class AttentionResidual(nn.Module):
    def __init__(self, block, width):
        super().__init__()
        self.block = block
        self.query = nn.Parameter(torch.empty(width))
        self.norm = nn.RMSNorm(width)

    def forward(self, completed, partial):
        values = torch.stack((*completed, partial), dim=-2)
        logits = self.norm(values).float() @ self.query.float()
        weights = logits.softmax(dim=-1).to(values)
        return self.block((values * weights.unsqueeze(-1)).sum(-2))


class AttnResSurgeon(HyperConnectionSurgeon[nn.Module, AttentionResidual, AttentionResidual]):
    def __init__(self, width):
        self.width = width

    def step0_load_architecture(self, source):
        target = AttentionResidual(source, self.width)
        parameter = next(source.parameters(), None)
        if parameter is not None:
            target.to(parameter)
        return ArchitectureSpec(type(source), target)

    @torch.no_grad()
    def step1_math_init(self, source, spec, calibration=None):
        target = spec.target
        target.query.zero_()
        target.norm.weight.fill_(1)
        return SurgeryState(target, set(target.state_dict()))
