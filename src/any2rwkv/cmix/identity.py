"""Retain a channel mixer with its original parameter assignments."""

from torch import nn

from ..utils.protocols import ArchitectureSpec, SurgeryState
from .base import CmixSurgeon


class IdentityCmixSurgeon(CmixSurgeon[nn.Module, nn.Module, nn.Module]):
    def step0_load_architecture(self, source):
        return ArchitectureSpec(type(source), source)

    def step1_math_init(self, source, spec, calibration=None):
        return SurgeryState(source, set(source.state_dict()))
