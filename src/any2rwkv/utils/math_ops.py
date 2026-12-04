"""Calibration and regression primitives shared by architecture surgeons."""

import torch

from .metrics import nmse


def least_squares(design: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Small-ridge normal-equation least squares, returning output-by-input weights."""
    design = design.float()
    target = target.float()
    rows, columns = design.shape
    ridge = ((design.square().sum() / columns).clamp_min(1.0)) * 1e-6
    if rows < columns:
        gram = design @ design.T
        gram.diagonal().add_(ridge)
        return torch.linalg.solve(gram, target).T @ design
    gram = design.T @ design
    gram.diagonal().add_(ridge)
    return torch.linalg.solve(gram, design.T @ target).T


def fit_channel_affine(actual: torch.Tensor, target: torch.Tensor):
    actual = actual.float().reshape(-1, actual.shape[-1])
    target = target.float().reshape(-1, target.shape[-1])
    actual_mean = actual.mean(0)
    target_mean = target.mean(0)
    centered_actual = actual - actual_mean
    centered_target = target - target_mean
    weight = (centered_actual * centered_target).sum(0) / centered_actual.square().sum(0).clamp_min(
        1e-12
    )
    bias = target_mean - weight * actual_mean
    fitted = actual * weight + bias
    return weight, bias, nmse(fitted, target)


def geometric_mean(value: torch.Tensor, dim=(0, 1)) -> torch.Tensor:
    return torch.exp(value.float().clamp_min(1e-30).log().mean(dim=dim))


def default_calibration(source, calibration, width):
    if calibration is not None:
        return calibration
    parameter = next(source.parameters())
    return torch.randn((2, 8, width), generator=torch.Generator().manual_seed(42)).to(parameter)
