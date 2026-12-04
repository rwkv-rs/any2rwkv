"""Track weights assigned by surgery independently of module initialization."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import torch
from torch import nn


class SurgeryIncompleteWarning(UserWarning):
    """The candidate still differs from its target weight contract."""


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    required: bool = True
    group: str = "canonical"


@dataclass
class WeightProgressReport:
    resolved: dict[str, tuple[int, ...]] = field(default_factory=dict)
    uninitialized: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    shape_mismatch: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = field(default_factory=dict)
    scaffold_remaining: list[str] = field(default_factory=list)

    @property
    def completion_ratio(self) -> float:
        total = len(self.resolved) + len(self.uninitialized) + len(self.missing)
        total += len(self.shape_mismatch)
        return len(self.resolved) / total if total else 1.0

    @property
    def is_complete(self) -> bool:
        return not (
            self.uninitialized or self.missing or self.shape_mismatch or self.scaffold_remaining
        )

    def _message(self, stage: str) -> str:
        return (
            f"{stage}: weight assignment {self.completion_ratio:.1%}; "
            f"uninitialized={self.uninitialized}, missing={self.missing}, "
            f"shape_mismatch={self.shape_mismatch}, scaffold_remaining={self.scaffold_remaining}"
        )

    def warn_if_incomplete(self, stage: str) -> None:
        if not self.is_complete:
            warnings.warn(self._message(stage), SurgeryIncompleteWarning, stacklevel=2)

    def assert_complete(self, stage: str) -> None:
        if not self.is_complete:
            raise RuntimeError(self._message(stage))


@dataclass(frozen=True)
class WeightContract:
    tensors: tuple[TensorSpec, ...]

    @classmethod
    def from_module(cls, target: nn.Module) -> WeightContract:
        return cls(
            tuple(
                TensorSpec(name, tuple(value.shape), value.dtype)
                for name, value in target.state_dict().items()
            )
        )

    def check(
        self, module: nn.Module, assigned_keys: set[str], *, scaffold_remaining=()
    ) -> WeightProgressReport:
        spec = {tensor.name: tensor for tensor in self.tensors}
        state = module.state_dict()
        report = WeightProgressReport(
            scaffold_remaining=sorted(set(state).difference(spec).union(scaffold_remaining))
        )
        for name, tensor in spec.items():
            if name not in state:
                if tensor.required:
                    report.missing.append(name)
                continue
            value = state[name]
            if tuple(value.shape) != tensor.shape:
                report.shape_mismatch[name] = (tensor.shape, tuple(value.shape))
            elif name not in assigned_keys or value.is_meta or not torch.isfinite(value).all():
                report.uninitialized.append(name)
            else:
                report.resolved[name] = tensor.shape
        return report
