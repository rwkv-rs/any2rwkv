"""Qwen-style gated delta rule to RWKV-7 TimeMix."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.rwkv.configuration_rwkv import RwkvConfig
from transformers.models.rwkv.modeling_rwkv import load_flash_rwkv2

from ..utils.math_ops import (
    calibration_fit_split,
    default_calibration,
    fit_channel_affine,
    geometric_mean,
    least_squares,
)
from ..utils.metrics import ErrorReport, nmse
from ..utils.protocols import ArchitectureSpec, DistillConfig, SurgeryState
from .base import (
    GaugeRwkvAttention,
    TmixSurgeon,
    _unscale_raw,
    absorb_output_residual,
    dplr_forward,
    dplr_scan,
    initialize_controls,
    prepare_wkv,
    rebalance_rwkv_gauge,
    rwkv_forward,
)

CLAMP_EPS = 1e-6
ALPHAS = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)


def _apply_shift(hidden: torch.Tensor, weight: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    previous = torch.cat((torch.zeros_like(hidden[:, :1]), hidden[:, :-1]), dim=1)
    shifted = hidden + (previous - hidden) * mu.view(1, 1, -1)
    return F.linear(shifted, weight).float()


def _closed_shift(source, segment: slice) -> tuple[torch.Tensor, torch.Tensor]:
    weight = source.in_proj_qkv.weight[segment].float()
    conv_weight = source.conv1d.weight.squeeze(1)[segment].float()
    c0, c1 = conv_weight[:, -1], conv_weight[:, -2]
    output_weight = (c0 + c1).unsqueeze(1) * weight
    numerator = ((c0 + c1) * c1).unsqueeze(1) * weight.square()
    denominator = (c0 + c1).square().unsqueeze(1) * weight.square()
    mu = numerator.sum(0) / denominator.sum(0).clamp_min(1e-12)
    mu = torch.nan_to_num(mu)
    return output_weight, mu


def _fit_shift_als(
    hidden, teacher, weight, mu, *, direction=False, row_weights=None, score=None, steps=4
):
    if direction:
        teacher = _unit(teacher)
    split = calibration_fit_split(hidden, hidden.shape[-1])
    validation = slice(split, None)

    def validation_error(w, mix):
        expected = teacher[validation]
        prediction = _apply_shift(
            hidden[validation], w.to(hidden.dtype), mix.to(hidden.dtype)
        ).reshape_as(expected)
        if score is not None:
            return score(prediction, validation)
        if direction:
            prediction = _unit(prediction)
        if row_weights is not None:
            rows = row_weights[validation].unsqueeze(-1)
            prediction, expected = prediction * rows, expected * rows
        return nmse(prediction, expected)

    baseline = best_error = validation_error(weight, mu)
    best = weight, mu
    if split is None:
        return best, baseline, best_error
    inputs = hidden[:split].float()
    x = inputs.flatten(0, 1)
    dx = (F.pad(inputs[:, :-1], (0, 0, 1, 0)) - inputs).flatten(0, 1)
    outputs = teacher[:split].flatten(0, 1)
    if row_weights is None:
        groups = ((outputs.flatten(1), None),)
        delta_gram = dx.T @ dx
    else:
        rows = row_weights[:split].flatten(0, 1).unsqueeze(-1)
        groups = tuple(zip(outputs.unbind(1), rows.unbind(1), strict=True))

    for _ in range(steps):
        shifted = x + dx * mu
        gram = x.new_zeros((x.shape[1], x.shape[1]))
        rhs = torch.zeros_like(mu)
        weights = []
        # Each head has its own row weights, but all heads share the token shift.
        for y, rows in groups:
            if rows is None:
                w = least_squares(shifted, y)
                weighted_dx, covariance = dx, delta_gram
            else:
                w = least_squares(shifted * rows, y * rows)
                weighted_dx = dx * rows
                covariance = weighted_dx.T @ weighted_dx
            residual = y - F.linear(x, w)
            if rows is not None:
                residual.mul_(rows)
            gram.addcmul_(covariance, w.T @ w)
            rhs.add_((weighted_dx * (residual @ w)).sum(0))
            weights.append(w)
        gram.diagonal().add_(gram.diagonal().mean().clamp_min(1.0) * 1e-6)
        mu, info = torch.linalg.solve_ex(gram, rhs)
        w = torch.cat(weights, dim=0)
        if info.item() or not (torch.isfinite(w).all() & torch.isfinite(mu).all()):
            break
        error = validation_error(w, mu)
        if math.isfinite(error) and error < best_error:
            best, best_error = (w, mu), error
    return best, baseline, best_error


def _gdn_parts(source, hidden, *, taps=None, activate=True, omit_bias=False):
    projected = source.in_proj_qkv(hidden).transpose(1, 2)
    weight = source.conv1d.weight.to(projected)
    if taps:
        weight = weight[..., -taps:]
    front = F.conv1d(
        projected,
        weight,
        None if omit_bias else source.conv1d.bias,
        padding=weight.shape[-1] - 1,
        groups=projected.shape[1],
    )[..., : hidden.shape[1]].transpose(1, 2)
    if activate:
        front = F.silu(front)
    query, key, value = front.float().split((source.key_dim, source.key_dim, source.value_dim), -1)
    repeats = source.num_v_heads // source.num_k_heads
    q, k = (
        tensor.unflatten(-1, (-1, source.head_k_dim)).repeat_interleave(repeats, 2)
        for tensor in (query, key)
    )
    v = value.unflatten(-1, (-1, source.head_v_dim))
    beta = source.in_proj_b(hidden).float().sigmoid().unsqueeze(-1)
    log_decay = -source.A_log.float().exp() * F.softplus(
        source.in_proj_a(hidden).float() + source.dt_bias.float()
    )
    z = source.in_proj_z(hidden).float().reshape_as(v)
    return q, k, v, beta, log_decay.unsqueeze(-1), z


def _unit(tensor):
    return tensor * (tensor.square().sum(-1, keepdim=True) + 1e-6).rsqrt()


def _gdn_raw(q, k, v, beta, decay, *, flash=True):
    key = _unit(k)
    read = _unit(q) / math.sqrt(q.shape[-1])
    erase = beta * decay.exp()
    flash = flash and q.is_cuda
    return dplr_forward(
        read,
        key,
        beta * v,
        -key,
        key * erase,
        decay,
        flash=flash,
        decay_scale=max(8.0, -decay.min().item() + 1e-3) if flash else 8.0,
    )


def _rms(source, raw):
    eps = source.config.rms_norm_eps if hasattr(source, "config") else source.layer_norm_epsilon
    return raw * (raw.square().mean(-1, keepdim=True) + eps).rsqrt() * source.norm.weight.float()


def _source_output(source, raw, z):
    return source.out_proj((_rms(source, raw) * F.silu(z)).flatten(-2).to(source.out_proj.weight))


def _erase_rate(target, xa):
    update = xa @ target.a1.to(xa.dtype) @ target.a2.to(xa.dtype)
    return (target.a0.flatten().float() + update.float()).sigmoid().to(xa.dtype)


class GDNScaffoldTimeMix(nn.Module):
    lambda_names = (
        "lambda_front",
        "lambda_rho",
        "lambda_gamma",
        "lambda_a",
        "lambda_w",
        "lambda_norm",
        "lambda_g",
    )

    def __init__(self, source, canonical):
        super().__init__()
        self.source = source
        self.canonical = canonical
        self.set_lambdas(0.0)

    def set_lambdas(self, value=1.0, **overrides):
        for name in self.lambda_names:
            setattr(self, name, overrides.get(name, value))

    def forward(self, hidden, v_first=None):
        target = self.canonical
        if all(getattr(self, name) == 1 for name in self.lambda_names):
            return rwkv_forward(target, hidden, v_first)
        raw_q, raw_k, raw_v, beta, source_decay, z = _gdn_parts(self.source, hidden)
        flash = hidden.is_cuda and hidden.dtype == torch.bfloat16
        delta = F.pad(hidden[:, :-1], (0, 0, 1, 0)) - hidden
        if flash:
            shifts = target._flash_shifts(hidden)
            if target.layer_idx and v_first is None:
                v_first = target.v_proj(hidden + delta * target.x_v)
            prepared = target._prepare_wkv(*shifts[:6], v_first)
            xa = shifts[4]
        else:
            prepared = prepare_wkv(target, hidden, v_first)
            xa = hidden + delta * target.x_a
        r, logits, k, v, left, right, gate, first = prepared
        shape = (target.num_heads, target.head_size)
        r, k, v, left, right, gate = (
            t.float().unflatten(-1, shape) for t in (r, k, v, left, right, gate)
        )
        source_key = _unit(raw_k)
        decay_bias = target.w0.flatten()
        decay_logits = logits.float() + decay_bias.float()
        if flash and target.tmix_hidden_size == target.hidden_size:
            decay_logits = decay_logits.to(hidden.dtype).float()
            decay_bias = None
        decay_scale = target.config.decay_scale
        decay_probability = decay_logits.sigmoid().unflatten(-1, shape)
        decay = source_decay.lerp(-decay_scale * decay_probability, self.lambda_w)
        source_read = _unit(raw_q) * (target.r_scale / math.sqrt(target.head_size))
        read = source_read.lerp(r, self.lambda_front * self.lambda_rho)
        direction = (-source_key).lerp(left, self.lambda_front)
        target_rate = _erase_rate(target, xa).float().unflatten(-1, shape)
        # The shared direction and nonnegative rates give a nonpositive rank-one eigenvalue.
        # Use the prepared right factor at the canonical endpoint to preserve its rounding.
        canonical_erase = (source_key * target_rate).lerp(right, self.lambda_front)
        erase = (-direction * (beta * source_decay.exp())).lerp(canonical_erase, self.lambda_a)
        write_key = source_key.lerp(k, self.lambda_front)
        value = (raw_v * beta).lerp(v, self.lambda_gamma)
        gate = F.silu(z).lerp(gate, self.lambda_g)
        if flash:
            backend = load_flash_rwkv2()
            max_decay = -decay.detach().min().item()
            if max_decay > decay_scale:
                decay_scale = max_decay + 1e-3
            # Encode the change relative to the prepared logits to keep the endpoint rounding.
            mixed_logit = (-decay / decay_scale).clamp(1e-8, 1 - CLAMP_EPS).logit()
            canonical_logit = decay_probability.clamp(1e-8, 1 - CLAMP_EPS).logit()
            correction = decay_logits - canonical_logit.flatten(-2)
            mixed_logits = mixed_logit.flatten(-2) + self.lambda_w * correction
            if decay_bias is not None:
                decay_bias = (self.lambda_w * decay_bias.float()).to(hidden.dtype)
                mixed_logits = mixed_logits - decay_bias.float()
            read, write_key, value, direction, erase = (
                t.flatten(-2).to(hidden.dtype).contiguous()
                for t in (read, write_key, value, direction, erase)
            )
            raw = backend.pretrain_tmix_wkv7_recurrent_bf16(
                read, mixed_logits.to(hidden.dtype).contiguous(), write_key, value, direction,
                erase, head_size=target.head_size, decay_bias=decay_bias, decay_scale=decay_scale,
            )
            raw = _unscale_raw(target, raw).reshape_as(read)
            student_features = backend.pretrain_tmix_readout_bf16(
                raw.contiguous(), read, write_key, value, target.r_k.to(hidden.dtype),
                target.g_norm.weight.to(hidden.dtype), target.g_norm.bias.to(hidden.dtype),
                gate.flatten(-2).to(hidden.dtype).contiguous(), head_size=target.head_size,
            ).reshape_as(gate)
            source_features = _rms(self.source, raw.float().reshape_as(gate)) * gate
            features = source_features.lerp(student_features.float(), self.lambda_norm)
        else:
            raw = dplr_scan(read, write_key, value, direction, erase, decay)[0]
            raw = _unscale_raw(target, raw)
            norm = target.g_norm(raw.reshape(-1, target.tmix_hidden_size).to(target.w0))
            shortcut = ((read * write_key) * target.r_k.float()).sum(-1, keepdim=True) * value
            norm = _rms(self.source, raw).lerp(
                norm.reshape_as(raw).float() + shortcut, self.lambda_norm
            )
            features = norm * gate
        return target.o_proj(features.flatten(-2).to(target.o_proj.weight)), first


def _fit_gate(source, target, hidden, z):
    width = target.tmix_hidden_size
    z = z.flatten(-2)
    gate = z.to(hidden.dtype).sigmoid().float()
    rank = 2 * width
    split = calibration_fit_split(hidden, max(rank, hidden.shape[-1]))
    if target.g1.shape[1] < rank:
        split = None
    training, validation = slice(None, split), slice(split, None)
    scale = (z[training] * gate[training].square()).sum((0, 1)) / (
        gate[training].square().sum((0, 1)).clamp_min(1e-12)
    )
    target.g1[:, :width].copy_(source.in_proj_z.weight.T)
    target.g2.zero_()
    target.g2[:width].diagonal().copy_(scale)
    expected = F.silu(z[validation])
    prior = target.g2[:width].diagonal().float()
    baseline = nmse(gate[validation] * prior, expected)
    error = baseline
    if split is not None:
        design = hidden[training].flatten(0, 1).float()
        constant = least_squares(design, torch.ones_like(design[:, :1])).T
        shifted = (target.g1[:, :width].float() - 2 * constant).to(target.g1)
        sigmoid = torch.cat((gate, (hidden @ shifted).sigmoid().float()), dim=-1)
        residual = F.silu(z[training]) - gate[training] * prior
        # Correlated sigmoid columns need ridge regularization around the diagonal fit.
        correction = least_squares(
            sigmoid[training].flatten(0, 1), residual.flatten(0, 1), ridge_factor=1e-2
        ).T
        correction[:width].diagonal().add_(prior)
        fitted = correction.to(target.g2)
        candidate = nmse(sigmoid[validation] @ fitted.float(), expected)
        if math.isfinite(candidate) and candidate < baseline:
            target.g1[:, width:rank].copy_(shifted)
            target.g2[:rank].copy_(fitted)
            error = candidate
    return {
        "D11_diagonal_gate_nmse": baseline,
        "D11_shifted_gate_nmse": error,
        "D11_shifted_gate_adopted": error < baseline,
    }


def _fit_gdn(source, target, hidden):
    q, k, v, beta, decay, z = _gdn_parts(source, hidden)
    raw = _gdn_raw(q, k, v, beta, decay)
    segments = (
        slice(source.key_dim),
        slice(source.key_dim, 2 * source.key_dim),
        slice(2 * source.key_dim, None),
    )
    front = [_closed_shift(source, segment) for segment in segments]
    repeats = source.num_v_heads // source.num_k_heads
    metrics = {}
    for index, (name, teacher) in enumerate(zip(("q", "k"), (q, k), strict=True)):
        teacher = teacher[:, :, ::repeats]
        front[index], baseline, refined = _fit_shift_als(
            hidden, teacher, *front[index], direction=True
        )
        metrics[f"D4_{name}_direction_closed_nmse"] = baseline
        metrics[f"D4_{name}_direction_als_nmse"] = refined
    front = [
        (
            weight.unflatten(0, (-1, target.head_size)).repeat_interleave(repeats, 0).flatten(0, 1),
            mu,
        )
        if index < 2
        else (weight, mu)
        for index, (weight, mu) in enumerate(front)
    ]
    closed_q, closed_k = (
        _apply_shift(hidden, weight.to(hidden.dtype), mu.to(hidden.dtype)).unflatten(
            -1, (-1, target.head_size)
        )
        for weight, mu in front[:2]
    )
    rho = geometric_mean((closed_q.square().sum(-1) + 1e-6).rsqrt()) / math.sqrt(target.head_size)
    erase = (beta * decay.exp()).squeeze(-1)
    logit_erase = erase.clamp(CLAMP_EPS, 1 - CLAMP_EPS).logit()
    a, b = source.in_proj_a(hidden).float(), source.in_proj_b(hidden).float()
    design = torch.cat((torch.ones_like(a[..., :1]), b, a), dim=-1)
    erase_fit = least_squares(design.flatten(0, 1), logit_erase.flatten(0, 1)).T
    target.a0.copy_(erase_fit[0].repeat_interleave(target.head_size).reshape_as(target.a0))
    rank = 2 * source.num_v_heads
    target.a1[:, :rank].copy_(torch.cat((source.in_proj_b.weight, source.in_proj_a.weight)).T)
    target.a2[:rank].copy_(erase_fit[1:].repeat_interleave(target.head_size, dim=1))
    fitted_erase = _erase_rate(target, hidden).float().reshape_as(closed_k)

    def write_key(ka):
        return (closed_k * (1 + (fitted_erase - 1) * ka)).to(hidden.dtype).float()

    split = calibration_fit_split(hidden, hidden.shape[-1])
    training, validation = slice(None, split), slice(split, None)
    weight, mu = front[2]
    grid = closed_k.new_tensor([0, 0.25, 0.5, 0.75, 1])

    # Candidate 1: uniform-erase geometric-mean write scaling.
    head_beta = beta.squeeze(-1)
    key_norm = (closed_k.square().sum(-1) + 1e-6).sqrt()
    head_erase = fitted_erase.mean(-1)
    gamma_grid = head_beta[..., None] / (
        key_norm[..., None] * (1 + (head_erase[..., None] - 1) * grid).clamp_min(1e-6)
    )
    geo_ka = grid[gamma_grid.clamp_min(1e-30).log().var((0, 1), unbiased=False).argmin(-1)]
    write_gain = head_beta / (key_norm * (1 + (head_erase - 1) * geo_ka).clamp_min(1e-6))
    geo_gamma = geometric_mean(write_gain)
    geo_v, geo_base, geo_ref = _fit_shift_als(
        hidden,
        v * write_gain.unsqueeze(-1),
        weight * geo_gamma.repeat_interleave(target.head_size)[:, None],
        mu,
    )

    # Candidate 2: outer-product projection weighted by student write-key norm.
    closed_v = _apply_shift(hidden, weight.to(hidden.dtype), mu.to(hidden.dtype)).reshape_as(v)
    teacher_key = beta * _unit(k)
    teacher_energy = teacher_key.square().sum(-1) * v.square().sum(-1)
    closed_value_energy = closed_v.square().sum(-1)
    value_cross = (closed_v * v).sum(-1)
    validation_energy = teacher_energy[validation].sum((0, 1))
    gains, errors = [], []
    for ka in grid:
        u = write_key(ka)
        energy = u.square().sum(-1) * closed_value_energy
        cross = (u * teacher_key).sum(-1) * value_cross
        gain = cross[training].sum((0, 1)) / energy[training].sum((0, 1)).clamp_min(1e-12)
        errors.append(
            energy[validation].sum((0, 1)) * gain.square()
            - 2 * cross[validation].sum((0, 1)) * gain
            + validation_energy
        )
        gains.append(gain)
    selected = torch.stack(errors).argmin(0, keepdim=True)
    outer_ka = grid[selected.squeeze(0)]
    outer_gain = torch.stack(gains).gather(0, selected).squeeze(0)
    u = write_key(outer_ka.unsqueeze(-1))
    key_energy = u.square().sum(-1, keepdim=True)
    key_cross = (u * teacher_key).sum(-1, keepdim=True)
    row_norm = key_energy.sqrt()
    projected_v = (key_cross / (key_energy + 1e-6)) * v
    aligned_v = (key_cross / torch.where(row_norm > 0, row_norm, 1)) * v
    orthogonal_energy = (
        teacher_energy[validation] - aligned_v[validation].square().sum(-1)
    ).clamp_min(0).sum()
    normalization = validation_energy.sum().clamp_min(1e-12)

    def write_error(prediction, part):
        parallel_error = (row_norm[part] * prediction - aligned_v[part]).square().sum()
        return ((parallel_error + orthogonal_energy) / normalization).item()

    outer_v, outer_base, outer_ref = _fit_shift_als(
        hidden,
        projected_v,
        weight * outer_gain.repeat_interleave(target.head_size)[:, None],
        mu,
        row_weights=row_norm.squeeze(-1),
        score=write_error,
    )

    for (w, m), name, gain in zip(front[:2], "rk", (rho, None), strict=True):
        if gain is not None:
            w = w * gain.repeat_interleave(target.head_size)[:, None]
        getattr(target, f"{name}_proj").weight.copy_(w)
        mix = getattr(target, f"x_{name}")
        mix.copy_(m.reshape_as(mix))

    decay_ratio = -decay.squeeze(-1) / target.config.decay_scale
    probability = decay_ratio.clamp(CLAMP_EPS, 1 - CLAMP_EPS)
    decay_logits = probability.logit()
    row_weight = (decay.squeeze(-1).exp() * probability * (1 - probability)).sqrt()
    alpha = decay.new_tensor(ALPHAS)
    for head in range(target.num_heads):
        basis = (a[..., head, None] * alpha).tanh().flatten(0, 1)
        design = F.pad(basis, (1, 0), value=1)
        rows = row_weight[..., head].reshape(-1, 1)
        fit = least_squares(design * rows, decay_logits[..., head].reshape(-1, 1) * rows)[0]
        channels = slice(head * target.head_size, (head + 1) * target.head_size)
        rank_slice = slice(head * len(ALPHAS), (head + 1) * len(ALPHAS))
        target.w0.flatten()[channels].fill_(fit[0])
        target.w1[:, rank_slice].copy_(source.in_proj_a.weight[head, :, None].float() * alpha)
        target.w2[rank_slice, channels].copy_(fit[1:, None].expand(-1, target.head_size))

    metrics.update(_fit_gate(source, target, hidden, z))
    norm = F.group_norm(
        raw.reshape(-1, target.tmix_hidden_size), target.num_heads, eps=target.g_norm.eps
    ).reshape_as(raw)
    weight, bias, norm_error = fit_channel_affine(norm.flatten(-2), _rms(source, raw).flatten(-2))
    target.g_norm.weight.copy_(weight)
    target.g_norm.bias.copy_(bias)
    target.o_proj.weight.copy_(source.out_proj.weight)

    def apply_write(ka_candidate, v_candidate):
        target.k_a.copy_(ka_candidate.repeat_interleave(target.head_size).reshape_as(target.k_a))
        target.v_proj.weight.copy_(v_candidate[0])
        target.x_v.copy_(v_candidate[1].reshape_as(target.x_v))

    teacher_val = _source_output(source, raw[validation], z[validation])
    apply_write(geo_ka, geo_v)
    geo_tmix_nmse = nmse(rwkv_forward(target, hidden[validation])[0], teacher_val)
    apply_write(outer_ka, outer_v)
    outer_tmix_nmse = nmse(rwkv_forward(target, hidden[validation])[0], teacher_val)
    adopt_outer = math.isfinite(outer_tmix_nmse) and outer_tmix_nmse < geo_tmix_nmse
    if not adopt_outer:
        apply_write(geo_ka, geo_v)
    metrics.update(
        D4_v_closed_nmse=outer_base if adopt_outer else geo_base,
        D4_v_als_nmse=outer_ref if adopt_outer else geo_ref,
        D4_v_outer_adopted=adopt_outer,
        D4_v_geo_tmix_nmse=geo_tmix_nmse,
        D4_v_outer_tmix_nmse=outer_tmix_nmse,
    )
    return {
        **metrics,
        "D9_legacy_decay_outside_fraction": (
            (-decay < math.exp(-0.5) * CLAMP_EPS) | (-decay > math.exp(-0.5) * (1 - CLAMP_EPS))
        )
        .float()
        .mean()
        .item(),
        "D9_legacy_fast_decay_outside_fraction": (-decay > math.exp(-0.5) * (1 - CLAMP_EPS))
        .float()
        .mean()
        .item(),
        "D9_decay_outside_fraction": ((decay_ratio < CLAMP_EPS) | (decay_ratio > 1 - CLAMP_EPS))
        .float()
        .mean()
        .item(),
        "D9_fast_decay_outside_fraction": (decay_ratio > 1 - CLAMP_EPS).float().mean().item(),
        "D9_slow_decay_outside_fraction": (decay_ratio < CLAMP_EPS).float().mean().item(),
        "D10_group_norm_affine_nmse": norm_error,
    }


class GDN2RWKVSurgeon(TmixSurgeon[nn.Module, GDNScaffoldTimeMix]):
    scaffold_type = GDNScaffoldTimeMix

    def __init__(self, *, decay_scale=8.0, target_config=None, layer_idx=None):
        self.decay_scale = decay_scale
        self.target_config = target_config
        self.layer_idx = layer_idx

    @staticmethod
    def config_for(source, *, decay_scale=8.0):
        heads = source.num_v_heads
        return RwkvConfig(
            hidden_size=source.in_proj_qkv.in_features,
            tmix_hidden_size=source.value_dim,
            head_size=128,
            decay_scale=decay_scale,
            decay_low_rank_dim=heads * len(ALPHAS),
            a_low_rank_dim=2 * heads,
            gate_low_rank_dim=2 * source.value_dim,
        )

    def step0_load_architecture(self, source):
        if source.head_k_dim != 128 or source.head_v_dim != 128:
            raise ValueError("GDN surgery requires 128-dimensional key and value heads")
        if source.num_v_heads % source.num_k_heads:
            raise ValueError("GDN value heads must be an integer multiple of key heads")
        cfg = self.target_config or self.config_for(source, decay_scale=self.decay_scale)
        idx = source.layer_idx if self.layer_idx is None else self.layer_idx
        target = GaugeRwkvAttention(cfg, idx).to(next(source.parameters()))
        return ArchitectureSpec(type(source), target, getattr(source, "config", None), cfg)

    @torch.no_grad()
    def step1_math_init(self, source, spec, calibration=None):
        target = spec.target
        assigned = initialize_controls(target)
        hidden = default_calibration(source, calibration, target.hidden_size)
        metrics = _fit_gdn(source, target, hidden)
        rebalance_rwkv_gauge(target)
        assigned.update(f"{name}_proj.weight" for name in "rkvo")
        return SurgeryState(
            self.scaffold_type(source, target),
            assigned,
            reports=[ErrorReport("math_init", metrics)],
        )

    def step2_intra_block_distill(
        self,
        state,
        source,
        batch_iter=None,
        *,
        steps=None,
        config: DistillConfig | None = None,
        val_iter=None,
        sharded=False,
        **lambdas,
    ):
        return self._distill_scaffold(
            state,
            source,
            batch_iter,
            steps=steps,
            config=config,
            val_iter=val_iter,
            lambdas=lambdas,
            sharded=sharded,
        )

    @torch.no_grad()
    def step3_absorb_error(self, state, source, calibration=None, *, v_first=None, batch_size=2):
        target = state.module.canonical
        if calibration is not None:

            def teacher(hidden):
                *parts, gate = _gdn_parts(source, hidden)
                raw = _gdn_raw(*parts)
                return _source_output(source, raw, gate), _rms(source, raw).flatten(-2)

            absorb_output_residual(
                target, calibration, teacher, v_first=v_first, batch_size=batch_size, fit_norm=True
            )
        return SurgeryState(target, state.assigned_keys, "absorb_error", state.reports)

    @torch.no_grad()
    def step5_collect_metrics(
        self, source, candidate, calibration=None, *, sharded=False, **kwargs,
    ):
        hidden = default_calibration(source, calibration, source.in_proj_qkv.in_features)
        if sharded and not len(hidden):
            return ErrorReport.from_tensors(
                "final", hidden, hidden, prefix="tmix_", distributed=True,
            )
        q, k, v, beta, decay, z = _gdn_parts(source, hidden)
        raw = _gdn_raw(q, k, v, beta, decay, flash=candidate is not None)
        teacher = _source_output(source, raw, z)
        if candidate is not None:
            return ErrorReport.from_tensors(
                "final", rwkv_forward(candidate, hidden)[0], teacher, prefix="tmix_",
                distributed=sharded,
            )
        report = ErrorReport("audit")
        for label, kwargs in (
            ("D1_two_taps", {"taps": 2}),
            ("D2_no_silu", {"activate": False}),
            ("D3_no_bias", {"omit_bias": True}),
        ):
            ablated = _gdn_parts(source, hidden, **kwargs)
            raw_ablated = _gdn_raw(*ablated[:5], flash=False)
            report.metrics[label] = nmse(_source_output(source, raw_ablated, z), teacher)
        initialized = self.step1_math_init(source, self.step0_load_architecture(source), hidden)
        target = initialized.module.canonical
        closed = tuple(
            _apply_shift(hidden.float(), *_closed_shift(source, segment))
            for segment in (
                slice(source.key_dim),
                slice(source.key_dim, 2 * source.key_dim),
                slice(2 * source.key_dim, None),
            )
        )
        repeats = source.num_v_heads // source.num_k_heads
        closed_q, closed_k = (
            projected.unflatten(-1, (-1, target.head_size)).repeat_interleave(repeats, 2)
            for projected in closed[:2]
        )
        closed_raw = _gdn_raw(closed_q, closed_k, closed[2].reshape_as(v), beta, decay, flash=False)
        report.metrics["D4_closed_front"] = nmse(_source_output(source, closed_raw, z), teacher)

        key = _unit(k)
        read = _unit(q) / math.sqrt(target.head_size)
        erase = beta * decay.exp()
        rho = geometric_mean((q.square().sum(-1) + 1e-6).rsqrt()) / math.sqrt(target.head_size)
        raw_read = dplr_scan(q * rho[None, None, :, None], key, beta * v, -key, key * erase, decay)[
            0
        ]
        report.metrics["D5_read_gain"] = nmse(_source_output(source, raw_read, z), teacher)
        key_norm = (k.square().sum(-1, keepdim=True) + 1e-6).sqrt()
        for label, ka in (
            ("D6_write_gain", 0.0),
            ("D7_write_key", target.k_a.float().reshape_as(k[0, 0])),
        ):
            factor = (1 + (erase - 1) * ka).clamp_min(1e-6)
            gamma = geometric_mean(beta / (key_norm * factor))
            substitute = dplr_scan(read, k * factor, v * gamma, -key, key * erase, decay)[0]
            report.metrics[label] = nmse(_source_output(source, substitute, z), teacher)
        rate = (
            (target.a0.flatten().float() + hidden.float() @ target.a1.float() @ target.a2.float())
            .sigmoid()
            .reshape_as(q)
        )
        raw_erase = dplr_scan(read, key, beta * v, -key, key * rate, decay)[0]
        report.metrics["D8_erase"] = nmse(_source_output(source, raw_erase, z), teacher)
        clamped = decay.clamp(
            -target.config.decay_scale * (1 - CLAMP_EPS), -target.config.decay_scale * CLAMP_EPS
        )
        logits = (hidden.float() @ target.w1.float()).tanh() @ target.w2.float()
        fitted = -target.config.decay_scale * (logits + target.w0.flatten().float()).sigmoid()
        for label, alternative in (("D9_clamp", clamped), ("D9_decay", fitted.reshape_as(q))):
            raw_decay = dplr_scan(
                read, key, beta * v, -key, key * beta * alternative.exp(), alternative
            )[0]
            report.metrics[label] = nmse(_source_output(source, raw_decay, z), teacher)
        normalized = target.g_norm(raw.reshape(-1, target.tmix_hidden_size).to(target.w0))
        grouped = normalized.float().reshape_as(raw) * F.silu(z)
        report.metrics["D10_group_norm"] = nmse(
            source.out_proj(grouped.flatten(-2).to(source.out_proj.weight)), teacher
        )
        sigmoid_gate = ((hidden.to(target.g1) @ target.g1).sigmoid() @ target.g2).reshape_as(z)
        gated = _rms(source, raw) * sigmoid_gate.float()
        report.metrics["D11_sigmoid_gate"] = nmse(
            source.out_proj(gated.flatten(-2).to(source.out_proj.weight)), teacher
        )
        report.metrics.update(initialized.reports[0].metrics)
        report.metrics["D12_canonical"] = nmse(rwkv_forward(target, hidden)[0], teacher)
        return report
