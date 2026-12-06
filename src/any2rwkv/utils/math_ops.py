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


def streaming_normal_equations(batches):
    """Accumulate the FP32 Gram and cross-product matrices from row batches."""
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
    return gram, cross


def solve_normal_equations(gram, cross, *, ridge_factor=1e-6):
    regularized = gram.clone()
    diagonal = regularized.diagonal(dim1=-2, dim2=-1)
    diagonal.add_(diagonal.mean(-1, keepdim=True).clamp_min(1.0) * ridge_factor)
    return torch.linalg.solve_ex(regularized, cross).result.transpose(-1, -2)


def streaming_least_squares(batches, *, ridge_factor=1e-6):
    """Fit output-by-input weights from an iterator of design and target row batches."""
    return solve_normal_equations(*streaming_normal_equations(batches), ridge_factor=ridge_factor)


def streaming_channel_affine(batches):
    """Fit (weight * actual + bias) * scale using weighted centered moments."""
    precision = torch.finfo(torch.float64)
    moments = None
    for actual, expected, scale in batches:
        shape = (-1, actual.shape[-1])
        actual, expected = actual.double().reshape(shape), expected.double().reshape(shape)
        scale = torch.ones_like(actual) if scale is None else scale.double().reshape(shape)
        squared_scale = scale.square()
        mass = squared_scale.sum(0)
        mean_x = (squared_scale * actual).sum(0) / mass.clamp_min(precision.tiny)
        mean_y = (scale * expected).sum(0) / mass.clamp_min(precision.tiny)
        design = (actual - mean_x) * scale
        xx = design.square().sum(0)
        xy = (design * (expected - mean_y * scale)).sum(0)
        if moments is not None:
            prior_mass, prior_x, prior_y, prior_xx, prior_xy = moments
            total = prior_mass + mass
            fraction = mass / total.clamp_min(precision.tiny)
            dx, dy = mean_x - prior_x, mean_y - prior_y
            cross_mass = prior_mass * fraction
            xx = prior_xx + xx + cross_mass * dx.square()
            xy = prior_xy + xy + cross_mass * dx * dy
            mean_x, mean_y = prior_x.lerp(mean_x, fraction), prior_y.lerp(mean_y, fraction)
            mass = total
        moments = mass, mean_x, mean_y, xx, xy
    variable = xx > mass * (mean_x * precision.eps).square()
    weight = torch.where(variable, xy / xx.clamp_min(precision.tiny), 0)
    return weight.float(), (mean_y - mean_x * weight).float()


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
