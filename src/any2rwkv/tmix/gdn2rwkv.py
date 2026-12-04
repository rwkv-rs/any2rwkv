"""Qwen-style gated delta rule to RWKV-7 TimeMix."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.rwkv.configuration_rwkv import RwkvConfig
from transformers.models.rwkv.modeling_rwkv import RwkvAttention, load_flash_rwkv2

from ..utils.metrics import ErrorReport, nmse
from ..utils.protocols import ArchitectureSpec, BlockSurgeon, SurgeryState, fit_outputs

CLAMP_EPS = 1e-6
ALPHAS = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)


def _apply_shift(hidden: torch.Tensor, weight: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    previous = torch.cat((torch.zeros_like(hidden[:, :1]), hidden[:, :-1]), dim=1)
    shifted = hidden + (previous - hidden) * mu.view(1, 1, -1)
    return F.linear(shifted, weight).float()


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


def geometric_mean(value: torch.Tensor, dim=(0, 1)) -> torch.Tensor:
    return torch.exp(value.float().clamp_min(1e-30).log().mean(dim=dim))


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


def _scan(r, k, v, left, right, log_decay, state=None):
    """DPLR recurrence, with the state indexed by key then value."""
    batch, _, heads, width = r.shape
    if state is None:
        state = r.new_zeros(batch, heads, width, width, dtype=torch.float32)
    else:
        state = state.float()
    output = []
    for rt, kt, vt, at, bt, wt in zip(
        *(tensor.float().unbind(1) for tensor in (r, k, v, left, right, log_decay)), strict=True
    ):
        correction = (at.unsqueeze(-2) @ state).squeeze(-2)
        state = (
            state * wt.exp().unsqueeze(-1)
            + bt.unsqueeze(-1) * correction.unsqueeze(-2)
            + kt.unsqueeze(-1) * vt.unsqueeze(-2)
        )
        output.append((rt.unsqueeze(-2) @ state).squeeze(-2))
    return torch.stack(output, dim=1), state


def _prepare(attn, hidden, first, shift=None):
    previous = (
        F.pad(hidden[:, :-1], (0, 0, 1, 0))
        if shift is None
        else torch.cat((shift[:, None], hidden[:, :-1]), dim=1)
    )
    delta = previous - hidden
    shifted = [hidden + delta * getattr(attn, f"x_{name}") for name in "rwkvag"]
    if attn.layer_idx and first is None:
        first = attn.v_proj(shifted[3])
    return attn._prepare_wkv(*shifted, first)


def _readout(attn, raw, r, k, v, gate):
    shape = (attn.num_heads, attn.head_size)
    normalized = attn.g_norm(raw.reshape(-1, attn.tmix_hidden_size).to(attn.g_norm.weight))
    shortcut = (r.float() * k.float()).unflatten(-1, shape) * attn.r_k.float()
    shortcut = shortcut.sum(-1, keepdim=True) * v.float().unflatten(-1, shape)
    boundary = normalized.reshape_as(r).float() + shortcut.flatten(-2)
    features = boundary * gate.float()
    return attn.o_proj(features.to(attn.o_proj.weight)), features


def _reference_features(attn, hidden, v_first=None, shift=None, state=None):
    r, decay, k, v, left, right, gate, first = _prepare(attn, hidden, v_first, shift)
    log_decay = -attn.config.decay_scale * (decay.float() + attn.w0.flatten().float()).sigmoid()
    shape = (attn.num_heads, attn.head_size)
    raw, next_state = _scan(
        *(value.unflatten(-1, shape) for value in (r, k, v, left, right, log_decay)),
        None if state is None else state.transpose(-1, -2),
    )
    return raw, (r, k, v, gate), first, next_state


def rwkv_attention_reference(attn: RwkvAttention, hidden, v_first=None, shift=None, state=None):
    """PyTorch reference for the pinned RwkvAttention, including its cache layout."""
    raw, readout, first, next_state = _reference_features(attn, hidden, v_first, shift, state)
    output, _ = _readout(attn, raw, *readout)
    return output, first, hidden[:, -1], next_state.transpose(-1, -2).contiguous()


def attention_forward(attn, hidden, v_first=None, *, cache=None):
    """Dispatch to the pinned FlashRWKV2 path or the PyTorch reference."""
    flash = hidden.is_cuda and hidden.dtype == torch.bfloat16
    shift = state = None
    if cache is not None:
        shift, state, _ = cache.layer_states(
            attn.layer_idx, hidden, training=torch.is_grad_enabled()
        )
    if flash and cache is not None and not torch.is_grad_enabled():
        r, decay, k, v, left, right, gate, first = _prepare(attn, hidden, v_first, shift)
        backend = load_flash_rwkv2()
        shape = (-1, attn.num_heads, attn.head_size)
        raw = cache.recurrent_forward(
            backend,
            *(value.reshape(shape).contiguous() for value in (r, decay, k, v, left, right)),
            state,
            attn.w0.flatten(),
            cache.recurrent_metadata(backend, *hidden.shape[:2], hidden.device),
        )
        output, _ = _readout(attn, raw, r, k, v, gate)
        cache.update_layer(attn.layer_idx, attention_shift=hidden[:, -1], training=False)
        return output, first
    if flash:
        if attn.layer_idx and v_first is None:
            previous = F.pad(hidden[:, :-1], (0, 0, 1, 0))
            if shift is not None:
                previous = torch.cat((shift[:, None], hidden[:, :-1]), dim=1)
            v_first = attn.v_proj(hidden + (previous - hidden) * attn.x_v)
        result = attn(hidden, v_first, shift, state, use_unfused_projections=True)
    else:
        result = rwkv_attention_reference(attn, hidden, v_first, shift, state)
    output, first, next_shift, next_state = result
    if cache is not None:
        cache.update_layer(attn.layer_idx, next_shift, next_state, training=torch.is_grad_enabled())
    return output, first


def initialize_controls(target):
    """Set a neutral recurrence and a constant unit gate before assigning projections."""
    assigned = set()
    with torch.no_grad():
        for name, parameter in target.named_parameters():
            if name in {"r_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight"}:
                continue
            parameter.fill_(
                {
                    "w0": -12,
                    "a0": -12,
                    "v0": -16,
                    "k_k": 1,
                    "g_norm.weight": 1,
                }.get(name, 0)
            )
            assigned.add(name)
        target.g2[0].fill_(2)
    return assigned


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


def _gdn_raw(q, k, v, beta, decay):
    key = _unit(k)
    read = _unit(q) / math.sqrt(q.shape[-1])
    erase = beta * decay.exp()
    return _scan(read, key, beta * v, -key, key * erase, decay)[0]


def _rms(source, raw):
    eps = source.config.rms_norm_eps if hasattr(source, "config") else source.layer_norm_epsilon
    return raw * (raw.square().mean(-1, keepdim=True) + eps).rsqrt() * source.norm.weight.float()


def _source_output(source, raw, z):
    return source.out_proj((_rms(source, raw) * F.silu(z)).flatten(-2).to(source.out_proj.weight))


def _calibration(source, calibration, width):
    if calibration is not None:
        return calibration
    parameter = next(source.parameters())
    return torch.randn((2, 8, width), generator=torch.Generator().manual_seed(42)).to(parameter)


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
            return attention_forward(target, hidden, v_first)
        raw_q, raw_k, raw_v, beta, source_decay, z = _gdn_parts(self.source, hidden)
        r, logits, k, v, left, right, gate, first = _prepare(target, hidden, v_first)
        shape = (target.num_heads, target.head_size)
        r, k, v, left, right, gate = (
            t.float().unflatten(-1, shape) for t in (r, k, v, left, right, gate)
        )
        source_key = _unit(raw_k)
        decay = (
            -target.config.decay_scale * (logits.float() + target.w0.flatten().float()).sigmoid()
        )
        decay = source_decay.lerp(decay.unflatten(-1, shape), self.lambda_w)
        read = (_unit(raw_q) / math.sqrt(target.head_size)).lerp(
            r, self.lambda_front * self.lambda_rho
        )
        direction = (-source_key).lerp(left, self.lambda_front)
        erase = (source_key * beta * source_decay.exp()).lerp(right, self.lambda_a)
        write_key = source_key.lerp(k, self.lambda_front)
        value = (raw_v * beta).lerp(v, self.lambda_gamma)
        raw = _scan(read, write_key, value, direction, erase, decay)[0]
        norm = target.g_norm(raw.flatten(-2).reshape(-1, target.tmix_hidden_size).to(target.w0))
        shortcut = (read * write_key * target.r_k).sum(-1, keepdim=True) * value
        norm = _rms(self.source, raw).lerp(
            norm.reshape_as(raw).float() + shortcut, self.lambda_norm
        )
        features = norm * F.silu(z).lerp(gate, self.lambda_g)
        return target.o_proj(features.flatten(-2).to(target.o_proj.weight)), first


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
        _apply_shift(hidden.float(), weight, mu).unflatten(-1, (-1, target.head_size))
        for weight, mu in front[:2]
    )
    rho = geometric_mean((closed_q.square().sum(-1) + 1e-6).rsqrt()) / math.sqrt(target.head_size)
    key_norm = (closed_k.square().sum(-1) + 1e-6).sqrt()
    head_beta = beta.squeeze(-1)
    erase = head_beta * decay.squeeze(-1).exp()
    grid = hidden.new_tensor([0, 0.25, 0.5, 0.75, 1], dtype=torch.float32)
    gamma_grid = head_beta[..., None] / (
        key_norm[..., None] * (1 + (erase[..., None] - 1) * grid).clamp_min(1e-6)
    )
    ka = grid[gamma_grid.clamp_min(1e-30).log().var((0, 1), unbiased=False).argmin(-1)]
    logit_erase = erase.clamp(CLAMP_EPS, 1 - CLAMP_EPS).logit()
    a, b = source.in_proj_a(hidden).float(), source.in_proj_b(hidden).float()
    design = torch.cat((torch.ones_like(a[..., :1]), b, a), dim=-1)
    erase_fit = least_squares(design.flatten(0, 1), logit_erase.flatten(0, 1)).T
    fitted_erase = (design @ erase_fit).sigmoid()
    gamma = geometric_mean(head_beta / (key_norm * (1 + (fitted_erase - 1) * ka).clamp_min(1e-6)))

    for (weight, mu), name, gain in zip(front, "rkv", (rho, None, gamma), strict=True):
        if gain is not None:
            weight = weight * gain.repeat_interleave(target.head_size)[:, None]
        getattr(target, f"{name}_proj").weight.copy_(weight)
        mix = getattr(target, f"x_{name}")
        mix.copy_(mu.reshape_as(mix))
    target.k_a.copy_(ka.repeat_interleave(target.head_size).reshape_as(target.k_a))
    target.a0.copy_(erase_fit[0].repeat_interleave(target.head_size).reshape_as(target.a0))
    rank = 2 * source.num_v_heads
    target.a1[:, :rank].copy_(torch.cat((source.in_proj_b.weight, source.in_proj_a.weight)).T)
    target.a2[:rank].copy_(erase_fit[1:].repeat_interleave(target.head_size, dim=1))

    decay_ratio = -decay.squeeze(-1) / target.config.decay_scale
    decay_logits = decay_ratio.clamp(CLAMP_EPS, 1 - CLAMP_EPS).logit()
    alpha = decay.new_tensor(ALPHAS)
    for head in range(target.num_heads):
        basis = (a[..., head, None] * alpha).tanh().flatten(0, 1)
        design = F.pad(basis, (1, 0), value=1)
        fit = least_squares(design, decay_logits[..., head].reshape(-1, 1))[0]
        channels = slice(head * target.head_size, (head + 1) * target.head_size)
        rank_slice = slice(head * len(ALPHAS), (head + 1) * len(ALPHAS))
        target.w0.flatten()[channels].fill_(fit[0])
        target.w1[:, rank_slice].copy_(source.in_proj_a.weight[head, :, None].float() * alpha)
        target.w2[rank_slice, channels].copy_(fit[1:, None].expand(-1, target.head_size))

    gate = z.sigmoid()
    scale = (z * gate.square()).sum((0, 1)) / gate.square().sum((0, 1)).clamp_min(1e-12)
    target.g1.copy_(source.in_proj_z.weight.T)
    target.g2.zero_()
    target.g2.diagonal().copy_(scale.flatten())
    norm = F.group_norm(
        raw.reshape(-1, target.tmix_hidden_size), target.num_heads, eps=target.g_norm.eps
    ).reshape_as(raw)
    weight, bias, norm_error = fit_channel_affine(norm.flatten(-2), _rms(source, raw).flatten(-2))
    target.g_norm.weight.copy_(weight)
    target.g_norm.bias.copy_(bias)
    target.o_proj.weight.copy_(source.out_proj.weight)
    return {
        "D9_decay_outside_fraction": ((decay_ratio < CLAMP_EPS) | (decay_ratio > 1 - CLAMP_EPS))
        .float()
        .mean()
        .item(),
        "D10_group_norm_affine_nmse": norm_error,
    }


def absorb_output(target, hidden, teacher, *, norm_target=None):
    """Fit channelwise normalization and the output residual on calibration activations."""
    raw, readout, _, _ = _reference_features(target, hidden)
    if norm_target is not None:
        flat = raw.reshape(-1, target.tmix_hidden_size)
        group = F.group_norm(flat, target.num_heads, eps=target.g_norm.eps)
        weight, bias, _ = fit_channel_affine(group, norm_target)
        target.g_norm.weight.copy_(weight)
        target.g_norm.bias.copy_(bias)
    prediction, features = _readout(target, raw, *readout)
    design = features.flatten(0, 1).float()
    residual = (teacher.float() - prediction.float()).flatten(0, 1)
    correction = least_squares(design, residual)
    target.o_proj.weight.add_(correction.to(target.o_proj.weight))


class GDN2RWKVSurgeon(BlockSurgeon[nn.Module, RwkvAttention, GDNScaffoldTimeMix]):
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
            gate_low_rank_dim=source.value_dim,
        )

    def step0_load_architecture(self, source):
        if source.head_k_dim != 128 or source.head_v_dim != 128:
            raise ValueError("GDN surgery requires 128-dimensional key and value heads")
        if source.num_v_heads % source.num_k_heads:
            raise ValueError("GDN value heads must be an integer multiple of key heads")
        cfg = self.target_config or self.config_for(source, decay_scale=self.decay_scale)
        idx = source.layer_idx if self.layer_idx is None else self.layer_idx
        target = RwkvAttention(cfg, idx).to(next(source.parameters()))
        return ArchitectureSpec(type(source), target, getattr(source, "config", None), cfg)

    @torch.no_grad()
    def step1_math_init(self, source, spec, calibration=None):
        target = spec.target
        assigned = initialize_controls(target)
        hidden = _calibration(source, calibration, target.hidden_size)
        metrics = _fit_gdn(source, target, hidden)
        assigned.update(f"{name}_proj.weight" for name in "rkvo")
        return SurgeryState(
            GDNScaffoldTimeMix(source, target),
            assigned,
            reports=[ErrorReport("math_init", metrics)],
        )

    def step2_intra_block_distill(self, state, source, batch_iter=None, *, steps=1, **lambdas):
        scaffold = state.module
        scaffold.set_lambdas(1.0, **lambdas)
        if batch_iter is not None:
            batches = (batch_iter,) if isinstance(batch_iter, torch.Tensor) else batch_iter
            pairs = []
            with torch.no_grad():
                for hidden in batches:
                    *components, gate = _gdn_parts(source, hidden)
                    pairs.append((hidden, _source_output(source, _gdn_raw(*components), gate)))
            fit_outputs(scaffold.canonical, pairs, lambda x: scaffold(x)[0], steps=steps)
        return state

    @torch.no_grad()
    def step3_absorb_error(self, state, source, calibration=None, **kwargs):
        target = state.module.canonical
        if calibration is not None:
            *parts, gate = _gdn_parts(source, calibration)
            source_raw = _gdn_raw(*parts)
            absorb_output(
                target,
                calibration,
                _source_output(source, source_raw, gate),
                norm_target=_rms(source, source_raw).flatten(-2),
            )
        return SurgeryState(target, state.assigned_keys, "absorb_error", state.reports)

    def step4_blockwise_distill(self, state, source_block, target_block=None, cache=None, **kwargs):
        return distill_block(state, target_block, cache, **kwargs)

    @torch.no_grad()
    def step5_collect_metrics(self, source, candidate, calibration=None, **kwargs):
        hidden = _calibration(source, calibration, source.in_proj_qkv.in_features)
        q, k, v, beta, decay, z = _gdn_parts(source, hidden)
        raw = _gdn_raw(q, k, v, beta, decay)
        teacher = _source_output(source, raw, z)
        if candidate is not None:
            return ErrorReport.from_tensors(
                "final", attention_forward(candidate, hidden)[0], teacher, prefix="tmix_"
            )
        report = ErrorReport("audit")
        for label, kwargs in (
            ("D1_two_taps", {"taps": 2}),
            ("D2_no_silu", {"activate": False}),
            ("D3_no_bias", {"omit_bias": True}),
        ):
            ablated = _gdn_parts(source, hidden, **kwargs)
            report.metrics[label] = nmse(_source_output(source, _gdn_raw(*ablated[:5]), z), teacher)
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
        closed_raw = _gdn_raw(closed_q, closed_k, closed[2].reshape_as(v), beta, decay)
        report.metrics["D4_closed_front"] = nmse(_source_output(source, closed_raw, z), teacher)

        key = _unit(k)
        read = _unit(q) / math.sqrt(target.head_size)
        erase = beta * decay.exp()
        rho = geometric_mean((q.square().sum(-1) + 1e-6).rsqrt()) / math.sqrt(target.head_size)
        raw_read = _scan(q * rho[None, None, :, None], key, beta * v, -key, key * erase, decay)[0]
        report.metrics["D5_read_gain"] = nmse(_source_output(source, raw_read, z), teacher)
        key_norm = (k.square().sum(-1, keepdim=True) + 1e-6).sqrt()
        for label, ka in (
            ("D6_write_gain", 0.0),
            ("D7_write_key", target.k_a.float().reshape_as(k[0, 0])),
        ):
            factor = (1 + (erase - 1) * ka).clamp_min(1e-6)
            gamma = geometric_mean(beta / (key_norm * factor))
            substitute = _scan(read, k * factor, v * gamma, -key, key * erase, decay)[0]
            report.metrics[label] = nmse(_source_output(source, substitute, z), teacher)
        rate = (
            (target.a0.flatten().float() + hidden.float() @ target.a1.float() @ target.a2.float())
            .sigmoid()
            .reshape_as(q)
        )
        raw_erase = _scan(read, key, beta * v, -key, key * rate, decay)[0]
        report.metrics["D8_erase"] = nmse(_source_output(source, raw_erase, z), teacher)
        clamped = decay.clamp(
            -target.config.decay_scale * (1 - CLAMP_EPS), -target.config.decay_scale * CLAMP_EPS
        )
        logits = (hidden.float() @ target.w1.float()).tanh() @ target.w2.float()
        fitted = -target.config.decay_scale * (logits + target.w0.flatten().float()).sigmoid()
        for label, alternative in (("D9_clamp", clamped), ("D9_decay", fitted.reshape_as(q))):
            raw_decay = _scan(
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
        report.metrics["D12_canonical"] = nmse(attention_forward(target, hidden)[0], teacher)
        return report


def distill_block(state, target_block, cache, *, forward=None, steps=0):
    if forward is not None and steps:
        hidden, first = (cache.load(), cache.load_v_first()) if cache is not None else (None, None)
        pairs, predict = forward(state.module, hidden, first)
        fit_outputs(state.module, pairs, predict, steps=steps)
    return state
