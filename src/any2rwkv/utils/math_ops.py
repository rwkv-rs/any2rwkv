"""Calibration and regression primitives shared by architecture surgeons."""

import torch

from .metrics import nmse


def least_squares(design: torch.Tensor, target: torch.Tensor, *, ridge_factor=1e-6) -> torch.Tensor:
    """Small-ridge normal-equation least squares, returning output-by-input weights."""
    design = design.float()
    target = target.float()
    rows, columns = design.shape
    ridge = (design.square().sum() / columns).clamp_min(1.0) * ridge_factor
    if rows < columns:
        gram = design @ design.T
        gram.diagonal().add_(ridge)
        return torch.linalg.solve(gram, target).T @ design
    gram = design.T @ design
    gram.diagonal().add_(ridge)
    return torch.linalg.solve(gram, design.T @ target).T


def streaming_least_squares(batches):
    """Fit output-by-input weights from an iterator of design and target row batches."""
    gram = cross = None
    for design, target in batches:
        design, target = design.float(), target.float()
        transposed = design.transpose(-1, -2)
        if gram is None:
            gram, cross = transposed @ design, transposed @ target
        elif design.ndim == 2:
            gram.addmm_(transposed, design)
            cross.addmm_(transposed, target)
        else:
            gram.baddbmm_(transposed, design)
            cross.baddbmm_(transposed, target)
    diagonal = gram.diagonal(dim1=-2, dim2=-1)
    diagonal.add_(diagonal.mean(-1, keepdim=True).clamp_min(1.0) * 1e-6)
    return torch.linalg.solve_ex(gram, cross).result.transpose(-1, -2)


def streaming_channel_affine(batches):
    """Fit (weight * actual + bias) * scale by accumulating channel moments."""
    moments = None
    for actual, expected, scale in batches:
        shape = (-1, actual.shape[-1])
        actual, expected = actual.float().reshape(shape), expected.float().reshape(shape)
        scale = torch.ones_like(actual) if scale is None else scale.float().reshape(shape)
        design = actual * scale
        batch_moments = torch.stack(
            [
                value.sum(0)
                for value in (
                    design.square(),
                    design * scale,
                    scale.square(),
                    design * expected,
                    scale * expected,
                )
            ]
        )
        moments = batch_moments if moments is None else moments.add_(batch_moments)
    xx, xs, ss, xy, sy = moments
    ss = ss.clamp_min(1e-12)
    weight = (xy - xs * sy / ss) / (xx - xs.square() / ss).clamp_min(1e-12)
    bias = (sy - xs * weight) / ss
    return weight, bias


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


def calibration_fit_split(hidden, min_train_rows):
    """Return the training sequence count for a fit with a sequence-level holdout."""
    count = len(hidden)
    split = count - max(count // 5, 1)
    return split if split >= 2 and split * hidden.shape[1] >= min_train_rows else None


def default_calibration(source, calibration, width):
    if calibration is not None:
        return calibration
    parameter = next(source.parameters())
    return torch.randn((2, 8, width), generator=torch.Generator().manual_seed(42)).to(parameter)
