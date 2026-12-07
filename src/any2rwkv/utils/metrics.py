"""Numeric error measures for layer and model surgery."""

from dataclasses import asdict, dataclass, field

import torch
import torch.distributed as dist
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
    def from_tensors(cls, stage, actual, expected, *, prefix="", distributed=False):
        if distributed:
            actual, expected = actual.detach().float(), expected.detach().float()
            diff = actual - expected
            totals = torch.stack((
                diff.square().sum(dtype=torch.float64),
                expected.square().sum(dtype=torch.float64),
                actual.square().sum(dtype=torch.float64),
                (actual * expected).sum(dtype=torch.float64),
                actual.new_tensor(actual.numel(), dtype=torch.float64),
            ))
            maximum = diff.abs().amax() if diff.numel() else diff.new_zeros(())
            dist.all_reduce(totals)
            dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
            error, energy, actual_energy, dot, count = totals.tolist()
            score = error / max(energy, count * 1e-12)
            cosine = dot / (max(energy**0.5, 1e-8) * max(actual_energy**0.5, 1e-8))
            return cls(stage, {
                prefix + "nmse": score,
                prefix + "cosine_similarity": cosine,
                prefix + "max_abs_error": maximum.item(),
                prefix + "relative_l2_error": score**0.5,
            })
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
