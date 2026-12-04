"""Numeric error measures for layer and model surgery."""

from dataclasses import asdict, dataclass, field

import torch
import torch.nn.functional as F


def nmse(actual: torch.Tensor, expected: torch.Tensor) -> float:
    actual, expected = actual.detach().float(), expected.detach().float()
    return ((actual - expected).square().mean() / expected.square().mean().clamp_min(1e-12)).item()


def cosine_similarity(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return F.cosine_similarity(
        actual.detach().float().flatten(), expected.detach().float().flatten(), dim=0
    ).item()


def max_abs_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return (actual.detach().float() - expected.detach().float()).abs().max().item()


def relative_l2_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return nmse(actual, expected) ** 0.5


@dataclass
class ErrorReport:
    stage: str
    metrics: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_tensors(cls, stage, actual, expected, *, prefix=""):
        return cls(
            stage,
            {
                prefix + "nmse": nmse(actual, expected),
                prefix + "cosine_similarity": cosine_similarity(actual, expected),
                prefix + "max_abs_error": max_abs_error(actual, expected),
                prefix + "relative_l2_error": relative_l2_error(actual, expected),
            },
        )

    def to_dict(self):
        return asdict(self)
