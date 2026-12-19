"""Grouped-query softmax attention to RWKV-7 TimeMix."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5TextRotaryEmbedding,
    apply_rotary_pos_emb,
)
from transformers.models.rwkv.configuration_rwkv import RwkvConfig
from transformers.models.rwkv.modeling_rwkv import load_flash_rwkv2

from ..utils.math_ops import (
    calibration_fit_split,
    default_calibration,
    geometric_mean,
    least_squares,
    solve_normal_equations,
    streaming_channel_affine,
    streaming_least_squares,
    streaming_normal_equations,
)
from ..utils.metrics import ErrorReport, nmse
from ..utils.protocols import ArchitectureSpec, DistillConfig, SurgeryState
from .base import (
    GaugeRwkvAttention,
    HybridSwaRwkvAttention,
    TmixSurgeon,
    _readout_boundary,
    _shift_inputs,
    absorb_output_residual,
    dplr_forward,
    dplr_scan,
    initialize_controls,
    prepare_wkv,
    readout,
    rwkv_forward,
    wkv_features,
)


def _geometry(source):
    config = source.config
    return config.num_attention_heads, config.num_key_value_heads, source.head_dim


def _gated(source):
    heads, _, width = _geometry(source)
    return source.q_proj.out_features == 2 * heads * width


def _rotary_embedding(source):
    return (
        Qwen3_5TextRotaryEmbedding(source.config)
        if getattr(source.config, "rope_parameters", None)
        else None
    )


def _gamma(source, name):
    norm = getattr(source, name, None)
    if norm is None:
        return source.q_proj.weight.new_ones(source.head_dim).float()
    weight = norm.weight.float()
    return weight + 1 if "qwen3_5" in type(norm).__module__ else weight


def _parts(source, hidden, rotary, position_ids=None):
    q_heads, kv_heads, width = _geometry(source)
    q = source.q_proj(hidden).unflatten(-1, (q_heads, -1))
    gate = None
    if _gated(source):
        q, gate = q.chunk(2, dim=-1)
        gate = gate.flatten(-2).float().sigmoid()
    k = source.k_proj(hidden).unflatten(-1, (kv_heads, width))
    v = source.v_proj(hidden).unflatten(-1, (kv_heads, width))
    q_norm, k_norm = q, k
    if hasattr(source, "q_norm"):
        q_norm, k_norm = source.q_norm(q), source.k_norm(k)
    q_norm, k_norm = q_norm.transpose(1, 2), k_norm.transpose(1, 2)
    q_rot, k_rot = q_norm, k_norm
    if rotary is not None:
        if position_ids is None:
            position_ids = torch.arange(hidden.shape[1], device=hidden.device)[None]
        q_rot, k_rot = apply_rotary_pos_emb(q_norm, k_norm, *rotary(hidden, position_ids))
    repeats = q_heads // kv_heads
    return (
        q.transpose(1, 2).float(),
        k.transpose(1, 2).repeat_interleave(repeats, 1).float(),
        q_norm.float(),
        k_norm.repeat_interleave(repeats, 1).float(),
        q_rot.float(),
        k_rot.repeat_interleave(repeats, 1).float(),
        v.transpose(1, 2).repeat_interleave(repeats, 1).float(),
        gate,
    )


def _exact(query, key, value, *, scaling, retention=1.0, mask=None):
    length = query.shape[2]
    delta = torch.arange(length, device=query.device)
    delta = delta[:, None] - delta[None, :]
    scores = (query @ key.transpose(-1, -2) * scaling).masked_fill(delta < 0, -torch.inf)
    if mask is not None:
        scores = scores.masked_fill(~mask, -torch.inf)
    probability = scores.softmax(-1)
    return (probability * retention ** delta.clamp_min(0)) @ value


def _prefix_write_probability(probability):
    # Average future queries' diagonal prefix probabilities weighted by their prefix mass.
    mass = probability.cumsum(-1).tril().sum(-2)
    return probability.sum(-2) / mass.clamp_min(torch.finfo(probability.dtype).tiny)


def _gated_features(heads, gate):
    features = heads.transpose(1, 2).flatten(-2)
    return features if gate is None else features * gate


def _project_output(source, heads, gate):
    return source.o_proj(_gated_features(heads, gate).to(source.o_proj.weight))


def _exact_features(source, hidden, rotary, position_ids=None):
    *_, query, key, value, gate = _parts(source, hidden, rotary, position_ids)
    return _gated_features(_exact(query, key, value, scaling=source.scaling), gate)


def exact_gqa_attention(source, hidden, *, rotary=None, position_ids=None):
    """Source softmax with repeated K/V heads, optional RMSNorm, RoPE and sigma gate."""
    if rotary is None:
        rotary = _rotary_embedding(source)
        if rotary is not None:
            rotary.to(hidden.device)
    features = _exact_features(source, hidden, rotary, position_ids)
    return source.o_proj(features.to(source.o_proj.weight))


def _split_heads(tensor, width):
    return tensor.unflatten(-1, (-1, width)).transpose(2, 3).flatten(1, 2)


def _feature(tensor):
    return F.elu(tensor) + 1.0001


def _fit_features(tensor, features):
    return torch.stack(
        [
            least_squares(x.flatten(0, 1), y.flatten(0, 1)).T
            for x, y in zip(tensor.unbind(1), features.unbind(1), strict=True)
        ]
    )


def _linear_features(tensor, matrix):
    return torch.einsum("bhtd,hdf->bhtf", tensor, matrix)


def _linear_attention(q, k, v, retention=1.0):
    scores = torch.tril(q @ k.transpose(-1, -2))
    if retention != 1.0:
        pos = torch.arange(q.shape[2], device=q.device)
        scores = scores * retention ** (pos[:, None] - pos[None, :]).clamp_min(0)
    return scores @ v, scores.sum(-1, keepdim=True)


def _normalized_heads(raw, target, affine=False):
    flat = raw.transpose(1, 2).reshape(-1, target.tmix_hidden_size)
    weight = target.g_norm.weight.float() if affine else None
    bias = target.g_norm.bias.float() if affine else None
    output = F.group_norm(flat, target.num_heads, weight, bias, target.g_norm.eps)
    return output.view(raw.shape[0], raw.shape[2], raw.shape[1], raw.shape[3]).transpose(1, 2)


class GQAScaffoldTimeMix(nn.Module):
    lambda_names = ("lambda_denominator", "lambda_rope", "lambda_qk_norm", "lambda_feature")

    def __init__(self, source, canonical):
        super().__init__()
        self.source = source
        self.canonical = canonical
        self.banks = canonical.tmix_hidden_size // source.o_proj.in_features
        self.rotary = _rotary_embedding(source)
        if self.rotary is not None:
            self.rotary.to(canonical.w0.device)
        for name in ("q_map", "k_map", "q_rms", "k_rms", "denominator_gauge"):
            self.register_buffer(name, None, persistent=False)
        self.set_lambdas(0.0)

    def set_lambdas(self, value=1.0, **overrides):
        for name in self.lambda_names:
            setattr(self, name, overrides.get(name, value))

    def _homotopy_qk(self, name, tensor):
        norm = getattr(self.source, f"{name}_norm", None)
        if norm is None:
            return tensor, tensor
        rms = (tensor.square().mean(-1, keepdim=True) + norm.eps).sqrt()
        gauge = getattr(self, f"{name}_rms")[None, :, None, None]
        weighted = tensor * _gamma(self.source, f"{name}_norm")
        return weighted / rms.pow(1 - self.lambda_qk_norm) / gauge.pow(self.lambda_qk_norm), (
            weighted / gauge
        )

    def forward(self, hidden, v_first=None, position_ids=None):
        target = self.canonical
        values = tuple(getattr(self, name) for name in self.lambda_names)
        if all(value == 1 for value in values):
            return rwkv_forward(target, hidden, v_first, position_ids=position_ids)
        if isinstance(target, HybridSwaRwkvAttention):
            output, first = rwkv_forward(target, hidden, v_first, position_ids=position_ids)
            exact = exact_gqa_attention(
                self.source, hidden, rotary=self.rotary, position_ids=position_ids,
            )
            return exact.lerp(output, sum(values) / len(values)), first
        r, logits, k, v, left, right, gate, first = prepare_wkv(target, hidden, v_first)
        if not any(values):
            return exact_gqa_attention(
                self.source, hidden, rotary=self.rotary, position_ids=position_ids
            ), first

        q, key, *_, source_value, source_gate = _parts(self.source, hidden, None)
        q, q_static = self._homotopy_qk("q", q)
        key, k_static = self._homotopy_qk("k", key)
        if self.rotary is not None and self.lambda_rope != 1:
            if position_ids is None:
                position_ids = torch.arange(hidden.shape[1], device=hidden.device)[None]
            angles = (
                position_ids.expand(3, -1, -1)[..., None].float()
                * self.rotary.inv_freq.float()
                * (1 - self.lambda_rope)
            )
            angles = self.rotary.recomposition_frequencies(angles)
            scale = self.rotary.attention_scaling
            q, key = apply_rotary_pos_emb(q, key, angles.cos() * scale, angles.sin() * scale)

        width = target.head_size

        def layout(features):
            return _split_heads(features, width).transpose(1, 2).repeat(1, 1, self.banks, 1)

        def correction(tensor, mapping):
            return torch.cat([
                _split_heads(_linear_features(tensor, bank), width).transpose(1, 2)
                for bank in mapping.unbind(0)
            ], dim=2)

        def split(features):
            return features.unflatten(-1, (target.num_heads, width)).float()

        feature = self.lambda_feature
        q_features, k_features = (_feature(layout(tensor)) for tensor in (q, key))
        read = q_features.lerp(
            split(r) + correction(q - q_static, self.q_map), feature
        )
        write = k_features.lerp(
            split(k) + correction(key - k_static, self.k_map), feature
        )
        value = layout(source_value).lerp(split(v), feature)
        log_decay = (
            -target.config.decay_scale * (logits.float() + target.w0.flatten().float()).sigmoid()
        )
        transition = (
            read,
            write,
            split(left) * feature,
            split(right) * feature,
            split(log_decay) * feature,
        )
        flash = hidden.is_cuda and hidden.dtype == torch.bfloat16 and feature != 0

        def scan(writes):
            read, write, left, right, decay = transition
            return dplr_forward(
                read,
                write,
                writes,
                left,
                right,
                decay,
                flash=flash,
                decay_scale=target.config.decay_scale,
            )

        if feature == 0:
            numerator, mass = _linear_attention(
                q_features.transpose(1, 2), k_features.transpose(1, 2), value.transpose(1, 2)
            )
            raw, denominator = numerator.transpose(1, 2), mass.transpose(1, 2)
        else:
            raw = scan(value)
            if self.lambda_denominator != 1:
                denominator = scan(torch.ones_like(value))[..., :1]
        if feature != 1:
            # Fade the portion of the exact kernel outside the positive feature map.
            exact = torch.cat([
                _split_heads(
                    _exact(
                        q, key, bank.flatten(-2).unflatten(-1, (-1, self.source.head_dim))
                        .transpose(1, 2), scaling=self.source.scaling,
                    ),
                    width,
                ).transpose(1, 2)
                for bank in value.chunk(self.banks, dim=2)
            ], dim=2)
            if feature == 0:
                raw = exact * denominator
            else:
                feature_raw, feature_mass = _linear_attention(
                    q_features.transpose(1, 2), k_features.transpose(1, 2), value.transpose(1, 2)
                )
                raw = raw + (exact * feature_mass.transpose(1, 2) - feature_raw.transpose(1, 2)) * (
                    1 - feature
                )

        shortcut = (read * write * target.r_k.float()).sum(-1, keepdim=True) * value
        boundary = self.lambda_denominator
        normalized = target.g_norm(
            raw.flatten(-2).reshape(-1, target.tmix_hidden_size).to(target.w0)
        )
        normalized = normalized.float().reshape_as(raw) + shortcut * feature
        if boundary != 1:
            divisor = denominator.abs().clamp_min(1e-8).pow(1 - boundary)
            divisor = divisor * self.denominator_gauge[None, None, :, None].pow(boundary)
            normalized = (raw / divisor).lerp(normalized, boundary)
        source_gate = (
            torch.ones_like(gate) if source_gate is None else source_gate.repeat(1, 1, self.banks)
        )
        gate = source_gate.float().lerp(gate.float(), feature)
        features = normalized.flatten(-2) * gate
        if max(values) < 1:
            weight = (self.source.o_proj.weight.repeat(1, self.banks) / self.banks).lerp(
                target.o_proj.weight, max(values)
            )
            return F.linear(features.to(weight), weight), first
        return target.o_proj(features.to(target.o_proj.weight)), first


def _control_basis(inputs, rank):
    # A deterministic randomized PCA on the uncentered projection directions. The
    # fitted intercept handles the mean after the RWKV tanh/linear activation.
    columns = min(rank, *inputs.shape)
    rng = torch.Generator().manual_seed(42)
    probe = torch.randn(inputs.shape[1], columns + 8, generator=rng).to(inputs)
    covariance = inputs.T @ inputs
    # Repeated calibration tokens can make the randomized range finder singular.
    ridge = covariance.diagonal().mean().clamp_min(1) * 1e-3
    covariance.diagonal().add_(ridge)
    basis = torch.linalg.qr(covariance @ probe, mode="reduced").Q
    _, vectors = torch.linalg.eigh(basis.T @ covariance @ basis)
    basis = (basis @ vectors[:, -columns:]).flip(1)
    scale = (inputs @ basis).square().mean(0).clamp_min(ridge / len(inputs)).sqrt()
    return F.pad(basis / scale * 0.5, (0, rank - columns))


def _fit_head_logits(design, probability, weight):
    design = F.pad(design, (1, 0), value=1)
    rows = weight.T.unsqueeze(-1)
    fit = streaming_least_squares([(design[None] * rows, probability.T.logit()[..., None] * rows)])
    return fit[:, 0, 0], fit[:, 0, 1:].T


def _readout_inputs(target, raw, r, k, v, gate):
    shape = (target.num_heads, target.head_size)
    group = F.group_norm(
        raw.reshape(-1, target.tmix_hidden_size).float(),
        target.num_heads, eps=target.g_norm.eps,
    ).reshape_as(gate)
    if k is None:
        return group, None, None, gate.float()
    return group, (r.float() * k.float()).unflatten(-1, shape), v.float(), gate.float()


def _shortcut(target, rk, value):
    if rk is None:
        return 0
    return ((rk * target.r_k.float()).sum(-1, keepdim=True)
            * value.reshape_as(rk)).flatten(-2)


def _boundary(target, group, rk, value):
    affine = group * target.g_norm.weight.float() + target.g_norm.bias.float()
    return affine.to(target.g_norm.weight).float() + _shortcut(target, rk, value)


def _fit_shortcut(target, batches):
    def equations():
        shape = (target.num_heads, target.head_size)
        for group, rk, value, gate, expected in batches:
            gated_value = (value * gate).reshape(-1, *shape).transpose(0, 1)
            rows = gated_value.square().sum(-1, keepdim=True).clamp_min(1e-12).sqrt()
            residual = expected - _boundary(target, group, rk, value) * gate
            residual = residual.reshape(-1, *shape).transpose(0, 1)
            yield rk.reshape(-1, *shape).transpose(0, 1) * rows, (
                (gated_value * residual).sum(-1, keepdim=True) / rows
            )

    gram, cross = streaming_normal_equations(equations())
    if gram.device.type == "cpu":
        # MKL's batched LU can fail on rank-deficient designs after ridge regularization.
        fit = torch.stack([
            solve_normal_equations(head_gram, head_cross)
            for head_gram, head_cross in zip(gram, cross, strict=True)
        ])
    else:
        fit = solve_normal_equations(gram, cross)
    return target.r_k.float() + fit.squeeze(1)


def _frontend_targets(
    source, hidden, rotary, window, sink, *, eviction_only=False, target=None,
):
    """Exact teacher output, complementary mass, and write probabilities by source position."""
    positions = torch.arange(hidden.shape[1], device=hidden.device)
    for batch in hidden.split(2):
        *_, query, key, value, _ = _parts(source, batch, rotary)
        trace = None
        if target is not None and target.heavy_hitter_slots:
            trace = target._frontend_inputs(
                batch, positions[None], None, return_salience=True,
            )[-1].trace
        numerator = query.new_zeros(query.shape[:-1])
        denominator = torch.zeros_like(numerator)
        masses, outputs = [], []
        for pos in positions.split(256):
            delta = pos[:, None] - positions
            rows = query.index_select(2, pos)
            score = (rows @ key.transpose(-1, -2)) * source.scaling
            probability = score.masked_fill(delta < 0, -torch.inf).softmax(-1)
            outputs.append(probability @ value)
            far = (delta >= window) & (positions >= sink) if window else delta >= 0
            if trace is not None:
                salient = trace.mask(pos.expand(len(batch), -1))
                far = far & ~salient.repeat_interleave(target.kv_groups, 1)
            far_probability = probability.masked_fill(~far, 0)
            masses.append(far_probability.sum(-1))
            # A delayed source is observable only by queries at least W tokens later.
            if eviction_only:
                probability = far_probability
            numerator += probability.sum(-2)
            active = far if eviction_only else delta >= 0
            denominator += probability.cumsum(-1).masked_fill(~active, 0).sum(-2)
        yield (
            torch.cat(masses, 2).transpose(1, 2),
            torch.cat(outputs, 2).transpose(1, 2).flatten(-2),
            (numerator / denominator.clamp_min(1e-20)).transpose(1, 2),
        )


class SampledFarTargets(NamedTuple):
    full: torch.Tensor
    local: torch.Tensor
    log_z_f: torch.Tensor
    log_z_l: torch.Tensor
    far_mass: torch.Tensor
    far_probs: torch.Tensor


def positive_mass_loss(log_z_f, log_z_l, teacher):
    return F.huber_loss(log_z_f, teacher.log_z_f) + F.binary_cross_entropy_with_logits(
        log_z_f - log_z_l, teacher.far_mass,
    )


class _PositiveBatch(NamedTuple):
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    valid: torch.Tensor
    log_z_l: torch.Tensor
    log_n: torch.Tensor
    log_rms: torch.Tensor
    local: torch.Tensor
    far: torch.Tensor
    router: torch.Tensor
    gate: torch.Tensor
    teacher: SampledFarTargets


def _positive_batch(target, hidden, first, queries, teacher, frontend=None):
    """Cache the fixed RWKV-7 read and sampled exact local attention once per document."""
    pos = torch.arange(hidden.size(1), device=hidden.device)[None]
    if frontend is None:
        frontend = target._frontend_inputs(hidden, pos, first, return_salience=True)
    inputs, gate, _, q, k, v, _, shortcut, salience = frontend
    raw, _ = target._scan(inputs, hidden)
    rows = torch.arange(len(hidden), device=hidden.device)[:, None]
    far = _readout_boundary(target, raw, inputs[0], *shortcut).unflatten(
        -1, (target.num_heads, target.head_size),
    )[rows, queries]
    q = q[rows, queries].float()
    window, sink = target.sliding_window_size, target.attention_sink_size
    if salience is not None:
        local, log_z_l = salience.local[rows, queries], salience.log_z[rows, queries]
        start = target.recurrent_start
        keys, values = salience.key[:, start:].clone(), salience.value[:, start:].clone()
        valid = queries[:, None, :, None] >= pos[:, start:]
        # Teacher probabilities are indexed by source position. The kernel state sees those
        # sources in handoff order, which can differ for every KV head.
        source = salience.trace.writes[..., start:] - window - target.heavy_hitter_slots
        source = source.repeat_interleave(target.kv_groups, 1)
        indices = source.unsqueeze(2).expand(-1, -1, queries.size(1), -1)
        teacher = teacher._replace(far_probs=teacher.far_probs.gather(-1, indices))
    else:
        delta = queries[:, :, None] - pos
        local_mask = (delta >= 0) & ((delta < window) | (pos < sink))
        keys, values = (
            t.transpose(1, 2).float().repeat_interleave(target.kv_groups, 1) for t in (k, v)
        )
        scores = (q.transpose(1, 2) @ keys.mT) * target.attn_scaling
        scores.masked_fill_(~local_mask[:, None], -torch.inf)
        local = (scores.softmax(-1) @ values).transpose(1, 2)
        log_z_l = scores.logsumexp(-1).transpose(1, 2)
        keys, values = k[:, sink:-window].clone(), v[:, sink:-window].clone()
        valid = delta[:, None, :, sink:-window] >= window
        teacher = teacher._replace(far_probs=teacher.far_probs[..., sink:-window])
    read = raw.reshape_as(inputs[0])[rows, queries]
    log_n, log_rms = target._router_stats(log_z_l, queries, read)
    router = target.recurrent_router(
        hidden[rows, queries].to(target.recurrent_router.weight),
    ).float()
    if target.recurrent_router_stats is not None:
        router += target._router_stat_logits(log_z_l, log_n, log_rms)
    return _PositiveBatch(
        q, keys, values, valid, log_z_l, log_n, log_rms, local, far,
        router, gate[rows, queries].float(), teacher,
    )


def _positive_prototypes(target, batches):
    """Lloyd updates in the metric E[((q-p) · (k-mu))²] for each query head."""
    width = target.head_size
    count = sum(batch.key.size(0) * batch.key.size(1) for batch in batches)
    mean = sum(batch.key.float().sum((0, 1)) for batch in batches) / count
    covariance = mean.new_zeros(target.num_kv_heads, width, width)
    for batch in batches:
        centered = (batch.key.float() - mean).flatten(0, 1).transpose(0, 1)
        covariance.baddbmm_(centered.mT, centered, alpha=1 / count)
    target.kernel_state_mu_k.copy_(mean.repeat_interleave(target.kv_groups, 0))
    covariance = covariance.repeat_interleave(target.kv_groups, 0)
    q = torch.cat([batch.query.flatten(0, 1) for batch in batches]).transpose(0, 1)
    indices = torch.arange(width, device=q.device) * q.size(1) // width
    prototypes = q.index_select(1, indices)
    weighted = q @ covariance
    for _ in range(8):
        norm = (prototypes @ covariance * prototypes).sum(-1)
        assignments = (norm[:, None] - 2 * (weighted @ prototypes.mT)).argmin(-1)
        membership = q.new_zeros(*q.shape[:2], width).scatter_(2, assignments[..., None], 1)
        counts = membership.sum(1).unsqueeze(-1)
        centers = membership.mT @ q / counts.clamp_min(1)
        prototypes = torch.where(counts > 0, centers, prototypes)
    target.kernel_state_p.copy_(prototypes)
    target.kernel_state_wq.copy_(prototypes.mT * width ** -0.5)


def _positive_prediction(target, batch):
    # Only M sampled rows are needed. This is the same normalized kernel as the scan.
    pi, scale = target._positive_query(batch.query)
    phi = target._positive_key(batch.key.repeat_interleave(target.kv_groups, 2))
    weights = (pi.transpose(1, 2) @ phi.transpose(1, 2).mT).masked_fill(~batch.valid, 0)
    denom = weights.sum(-1)
    probs = weights / denom.clamp_min(1e-8).unsqueeze(-1)
    log_plus = scale + (denom + 1e-8).log().transpose(1, 2)
    values = batch.value.transpose(1, 2).float().repeat_interleave(target.kv_groups, 1)
    positive = (probs @ values).transpose(1, 2)
    log_z_f = target.kernel_state_mass(
        log_plus, batch.log_z_l, batch.query, batch.log_n, batch.log_rms,
    )
    # Fit the content gate without letting it suppress mass to compensate for the RWKV-7 read.
    candidate, _ = target._positive_route(
        log_z_f.detach(), log_plus.detach(), batch.log_z_l, batch.router,
        batch.local, batch.far, positive.detach(),
    )
    return probs, log_plus, log_z_f, candidate


@torch.no_grad()
def calibrate_kernel_state(target, samples, *, steps=192, lr=0.003):
    """Fit the conditional kernel and mass, then solve the projected residual mixture."""
    batches = [_positive_batch(target, *sample) for sample in samples]
    target._initialize_kernel_state()
    _positive_prototypes(target, batches)
    projection = target.o_proj.weight.detach().float()
    params = [
        p for name, p in target.named_parameters()
        if name.startswith("kernel_state_")
        and not name.startswith(("kernel_state_res", "kernel_state_mu_k"))
    ]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0, fused=projection.is_cuda)

    before = torch.stack([
        (_positive_prediction(target, batch)[2] - batch.teacher.log_z_f).abs().mean()
        for batch in batches
    ]).mean()
    with torch.enable_grad():
        for step in range(steps):
            batch = batches[step % len(batches)]
            teacher = batch.teacher
            probs, log_plus, log_z_f, candidate = _positive_prediction(target, batch)
            exact = teacher.far_probs
            kl = F.kl_div(probs.clamp_min(1e-30).log(), exact, reduction="sum") / log_plus.numel()
            loss = kl + 0.5 * F.huber_loss(log_plus, teacher.log_z_f)
            loss = loss + positive_mass_loss(log_z_f, batch.log_z_l, teacher)
            predicted = F.linear(candidate.flatten(-2) * batch.gate, projection)
            energy = (teacher.full.float() - teacher.local.float()).square().sum()
            loss = loss + (predicted - teacher.full.float()).square().sum() / energy.clamp_min(1e-8)
            optimizer.zero_grad(set_to_none=True)
            loss.backward(inputs=params)
            optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    # The dynamic residual starts at zero. Solve for all head biases jointly since
    # o_proj mixes the heads, using only H x H normal equations across documents.
    heads = target.num_heads
    gram = projection.new_zeros(heads, heads)
    rhs = projection.new_zeros(heads)
    errors = []
    for batch in batches:
        _, _, log_z_f, candidate = _positive_prediction(target, batch)
        errors.append((log_z_f - batch.teacher.log_z_f).abs().mean())
        alpha = batch.router.sigmoid().unsqueeze(-1)
        baseline = (1 - alpha) * batch.local + alpha * batch.far
        error = batch.teacher.full.float() - F.linear(baseline.flatten(-2) * batch.gate, projection)
        delta = (candidate - baseline) * batch.gate.view_as(candidate)
        design = torch.einsum("bthd,ohd->btoh", delta, projection.unflatten(1, (heads, -1)))
        design = design.reshape(-1, heads)
        gram.addmm_(design.T, design)
        rhs.addmv_(design.T, error.flatten())
    strength = torch.zeros_like(rhs)
    rate = gram.abs().sum(1).amax().clamp_min(1e-12).reciprocal()
    for _ in range(100):
        strength = (strength + rate * (rhs - gram @ strength)).clamp(0, 1)
    target.kernel_state_res_logit.copy_(strength.logit(eps=1e-4))
    after = torch.stack(errors).mean()
    return {"logz_mae_before": before.item(), "logz_mae_after": after.item(), "steps": steps}


def _fit_frontend_readout(target, hidden, teacher, split, v_first, recall_ok):
    """Alternate the far readout and router, selecting by projected correction NMSE."""
    router = target.recurrent_router
    positions = torch.arange(hidden.shape[1], device=hidden.device)[None]
    use = slice(target.recurrent_start if router is not None else 0, None)
    projection = target.o_proj.weight.float()

    def batches(begin, end):
        for start in range(begin, end, 2):
            indices = slice(start, min(start + 2, end))
            batch = hidden[indices]
            first = None if v_first is None else v_first[indices]
            _, expected, _ = teacher[start // 2]
            frontend = target._frontend_inputs(batch, positions, first, return_salience=True)
            inputs, gate, _, q, k, v, _, shortcut, salience = frontend
            raw, _ = target._scan(inputs, batch)
            group, rk, value, gate = _readout_inputs(target, raw, inputs[0], *shortcut, gate)
            offset = None
            if router is None:
                local = torch.zeros_like(expected)
            else:
                if salience is not None:
                    local, log_z_l = salience.local, salience.log_z
                else:
                    local, log_z_l = target._local_attention(q, k, v, positions, None, None)
                local = local.flatten(-2)
                if target.recurrent_router_stats is not None:
                    stats = target._router_stats(log_z_l, positions, raw)
                    offset = target._router_stat_logits(log_z_l, *stats)[:, use]
            yield (batch[:, use], offset, group[:, use], None if rk is None else rk[:, use],
                   None if value is None else value[:, use], gate[:, use], local[:, use],
                   (expected[:, use] - local[:, use]) * gate[:, use])

    valid = tuple(batches(split or 0, len(hidden)))
    train = tuple(batches(0, split)) if split else valid
    energy = sum(F.linear(r, projection).square().sum() for *_, r in valid).clamp_min(1e-12)

    def equations(data):
        for batch, offset, group, rk, value, gate, local, residual in data:
            scale = gate
            if router is not None:
                logits = router(batch.to(router.weight)).float()
                if offset is not None:
                    logits = logits + offset
                alpha = logits.sigmoid()
                scale = gate * alpha.repeat_interleave(target.head_size, dim=-1)
            yield group, rk, value, scale, residual + scale * local

    def score():
        error = 0
        for group, rk, value, scale, expected in equations(valid):
            diff = _boundary(target, group, rk, value) * scale - expected
            error = error + F.linear(diff, projection).square().sum()
        return (error / energy).item()

    def fit_readout():
        # Channel regression proposes a direction. Solve for its step length after
        # W_O so that correlated heads and the actual deployed gate enter the fit.
        parameters = [target.g_norm.weight, target.g_norm.bias]
        if target.recurrent_shortcut:
            parameters.append(target.r_k)
        original = [p.clone() for p in parameters]
        weight, bias = streaming_channel_affine(
            (group, expected - _shortcut(target, rk, value) * scale, scale)
            for group, rk, value, scale, expected in equations(train)
        )
        target.g_norm.weight.copy_(weight)
        target.g_norm.bias.copy_(bias)
        if target.recurrent_shortcut:
            target.r_k.copy_(_fit_shortcut(target, equations(train)))
        fitted = [p.clone() for p in parameters]
        dot = norm = 0
        for group, rk, value, scale, expected in equations(train):
            base = group * original[0] + original[1]
            if target.recurrent_shortcut:
                base = base + ((rk * original[2]).sum(-1, keepdim=True)
                               * value.reshape_as(rk)).flatten(-2)
            delta = F.linear((_boundary(target, group, rk, value) - base) * scale, projection)
            dot = dot + (delta * F.linear(expected - base * scale, projection)).sum()
            norm = norm + delta.square().sum()
        step = (dot / norm.clamp_min(1e-12)).clamp(0, 1)
        for param, old, new in zip(parameters, original, fitted, strict=True):
            param.copy_(old.lerp(new, step.to(old)))

    before = score()
    parameters = [target.g_norm.weight, target.g_norm.bias, target.r_k]
    if router is not None:
        parameters.extend(router.parameters())

    def accept_fit(best):
        for fraction in (1.0, 0.5, 0.25, 0.125):
            if fraction < 1:
                for param, old in zip(parameters, original, strict=True):
                    param.lerp_(old, 0.5)
            error = score()
            if error < best and recall_ok():
                return error
        for param, old in zip(parameters, original, strict=True):
            param.copy_(old)
        return best

    original = [p.clone() for p in parameters]
    fit_readout()
    mass_error = accept_fit(before)
    if router is None or not split:
        return before, mass_error, mass_error

    def router_rows():
        for batch, offset, group, rk, value, gate, local, residual in train:
            direction = (_boundary(target, group, rk, value) - local) * gate
            d, r = F.linear(direction, projection), F.linear(residual, projection)
            alpha = (d * r).sum(-1) / d.square().sum(-1).clamp_min(1e-12)
            logits = alpha.clamp(1e-4, 1 - 1e-4).logit().reshape(-1, 1)
            if offset is not None:
                # The fitted logit is shared across heads. Keep learned stat weights fixed.
                logits = logits - offset.mean(-1).reshape(-1, 1)
            weight = r.norm(dim=-1).reshape(-1, 1)
            design = F.pad(batch.flatten(0, 1).float(), (1, 0), value=1)
            yield design * weight, logits * weight

    original = [p.clone() for p in parameters]
    coefficients = streaming_least_squares(router_rows(), ridge_factor=1e-2)
    router.weight.copy_(coefficients[:, 1:])
    router.bias.copy_(coefficients[:, 0])
    fit_readout()
    return before, mass_error, accept_fit(mass_error)


def _fit_frontend_controls(target, controls, write):
    """Split each head's log retention equally between diagonal decay and isotropic erase."""
    width = target.head_size
    # Heads with larger prefix writes adapt faster. Reserve a near-neutral recall head.
    horizons = write.new_tensor([4096, 8192, 16384, 32768, 131072])
    mean = write.mean(0)
    rank = mean.argsort(descending=True).argsort()
    index = (rank * (len(horizons) - 1) / max(1, target.num_heads - 1)).round().long()
    half_life = horizons[index]
    # For effective half-life H, use diagonal half-life 2H and solve
    # d - sigmoid(a0)/D = 2**(-1/H). expm1 preserves the small difference.
    modulation = (write / mean.clamp_min(1e-8)).clamp(0.5, 2.0)
    hazard = math.log(2) * modulation / (2 * half_life)
    decay = (hazard / target.config.decay_scale).clamp(1e-8, 0.99)
    erase = (-width * (-hazard).exp() * (-hazard).expm1()).clamp(1e-8, 0.99)
    for prefix, probability in (("w", decay), ("a", erase)):
        bias, down, up = (getattr(target, f"{prefix}{i}") for i in range(3))
        basis = _control_basis(controls, down.shape[1]).to(down)
        design = controls @ basis.float()
        if prefix == "w":
            design = design.tanh()
        logits = probability.logit()
        x_mean, y_mean = design.mean(0), logits.mean(0)
        output = least_squares(design - x_mean, logits - y_mean, ridge_factor=0.1).T
        output = output / output.norm(dim=0).clamp_min(1)
        # Keep the zero-input intercept within the physical range of the fitted targets.
        intercept = (y_mean - x_mean @ output).clamp(logits.amin(0), logits.amax(0))
        bias.flatten().copy_(intercept.repeat_interleave(width))
        down.copy_(basis)
        up.copy_(output.repeat_interleave(width, dim=-1))


def _fit_frontend(source, target, hidden, scaffold, *, dynamic_init, min_recall):
    heads, kv_heads, width = _geometry(source)
    if target.num_kv_heads % kv_heads:
        raise ValueError("GQA frontend num_kv_heads must be a multiple of source kv_heads")
    group_repeats = target.num_kv_heads // kv_heads
    weight = source.q_proj.weight.unflatten(0, (heads, -1))
    target.r_proj.weight.copy_(weight[:, :width].flatten(0, 1))
    for name in ("k_proj", "v_proj"):
        original = getattr(source, name).weight.unflatten(0, (kv_heads, width))
        getattr(target, name).weight.copy_(
            original.repeat_interleave(group_repeats, 0).flatten(0, 1)
        )
    target.o_proj.weight.copy_(source.o_proj.weight)
    if _gated(source):
        channels = heads * width
        if target.g1.shape[1] < channels:
            raise ValueError("The GQA sigmoid gate requires one source bank of gate rank")
        target.g1[:, :channels].copy_(weight[:, width:].flatten(0, 1).T)
        target.g2.zero_()
        target.g2[:channels].diagonal().fill_(1)
    if target.q_norm is not None and getattr(source, "q_norm", None) is not None:
        target.q_norm.weight.copy_(source.q_norm.weight)
        target.k_norm.weight.copy_(source.k_norm.weight)
    if target.recurrent_router is not None:
        target.recurrent_router.bias.fill_(math.log(1e-4 / (1 - 1e-4)))
    window, sink = target.sliding_window_size, target.attention_sink_size
    if window and hidden.shape[1] <= target.recurrent_start:
        return {"frontend_far_fit_tokens": 0}

    teacher = tuple(_frontend_targets(
        source, hidden, scaffold.rotary, window, sink, eviction_only=target.recurrent_on_eviction,
        target=target,
    ))
    split = calibration_fit_split(hidden, target.hidden_size)
    if split:
        split -= split % 2
    train = slice(None, split)
    start = target.recurrent_start if window else 0
    controls = hidden[train, start:].float().flatten(0, 1)
    metrics = {"frontend_far_fit_tokens": len(controls)}
    if target.recurrent_router is not None:
        logits = torch.cat([mass for mass, _, _ in teacher])[train, start:].flatten(0, 1)
        design = F.pad(controls, (1, 0), value=1)
        coefficients = streaming_least_squares(
            [(design, logits.clamp(1e-4, 1 - 1e-4).logit())], ridge_factor=1e-3,
        )
        target.recurrent_router.weight.copy_(coefficients[:, 1:])
        target.recurrent_router.bias.copy_(coefficients[:, 0])
        metrics["frontend_router_mass_nmse"] = nmse(
            target.recurrent_router(controls.to(target.recurrent_router.weight)).float().sigmoid(),
            logits,
        )

    recall_ok = _frontend_recall_guard(target, min_recall)
    before, mass_error, best = _fit_frontend_readout(
        target, hidden, teacher, split, None, recall_ok,
    )
    adopted = False
    if dynamic_init and split:
        parameters = [
            target.w0, target.w1, target.w2, target.a0, target.a1, target.a2,
            target.g_norm.weight, target.g_norm.bias, target.r_k,
        ]
        if target.recurrent_router is not None:
            parameters.extend(target.recurrent_router.parameters())
        static = tuple(parameter.clone() for parameter in parameters)
        sources = slice(sink, -window) if target.recurrent_on_eviction else slice(start, None)
        write = torch.cat([write for _, _, write in teacher])[train, sources].flatten(0, 1)
        _fit_frontend_controls(target, hidden[train, sources].float().flatten(0, 1), write)
        if recall_ok():
            _, _, candidate = _fit_frontend_readout(target, hidden, teacher, split, None, recall_ok)
            if candidate < best:
                best, adopted = candidate, True
        if not adopted:
            for parameter, value in zip(parameters, static, strict=True):
                parameter.copy_(value)
        else:
            metrics["frontend_11823_far_nmse"] = best
    return metrics | {
        "frontend_11823_adopted": adopted,
        "frontend_far_nmse_before": before,
        "frontend_mass_correction_nmse": mass_error,
        "frontend_far_nmse_after": best,
    }


def _frontend_recall_guard(target, min_recall):
    distances = (1024,) if min_recall is None else (128, 256, 512, 1024)

    def recall():
        return evaluate_gqa_recall(
            target, distances, use_flash=target.r_proj.weight.is_cuda
            and target.r_proj.weight.dtype == torch.bfloat16,
        )

    baseline = recall()
    thresholds = {
        f"recall_{distance}_hit_at_1": max(
            baseline[f"recall_{distance}_hit_at_1"], min_recall or 0.9,
        )
        for distance in distances
    }

    def accepted():
        metrics = recall()
        return all(metrics[name] >= threshold for name, threshold in thresholds.items())

    return accepted


def _fit_gqa(source, target, hidden, scaffold, *, dynamic_init, accept):
    q_heads, kv_heads, width = _geometry(source)
    repeats = q_heads // kv_heads
    banks, size = scaffold.banks, target.head_size
    channels = q_heads * width
    split = calibration_fit_split(hidden, width)
    train, validation = slice(None, split), slice(split, None)
    q, k, _, _, qr, kr, v, gate = _parts(source, hidden, scaffold.rotary)
    q_weight = source.q_proj.weight.float().reshape(q_heads, -1, hidden.shape[-1])
    k_weight = source.k_proj.weight.float().reshape(kv_heads, width, -1)
    k_weight = k_weight.repeat_interleave(repeats, 0)
    v_weight = source.v_proj.weight.reshape(kv_heads, width, -1).repeat_interleave(repeats, 0)
    weights, inputs = [], []
    for name, raw, weight in (("q", q, q_weight[:, :width]), ("k", k, k_weight)):
        if hasattr(source, f"{name}_norm"):
            rms = (raw[train].square().mean(-1) + getattr(source, f"{name}_norm").eps).sqrt()
            norm_gauge = geometric_mean(rms, (0, 2))
            setattr(scaffold, f"{name}_rms", norm_gauge)
            gauge = _gamma(source, f"{name}_norm")[None, :] / norm_gauge[:, None]
            weight = weight * gauge.unsqueeze(-1)
            raw = raw * gauge[None, :, None, :]
        weights.append(weight)
        inputs.append(raw)

    v_weight = v_weight.flatten(0, 1)
    target.v_proj.weight.copy_(v_weight.repeat(banks, 1))
    target.o_proj.weight.zero_()
    target.o_proj.weight[:, :channels].copy_(source.o_proj.weight)
    if gate is not None:
        if target.g1.shape[1] < channels:
            raise ValueError("The GQA sigmoid gate requires at least one source bank of gate rank")
        target.g1[:, :channels].copy_(q_weight[:, width:].reshape(channels, -1).T)
        target.g2.zero_()
        for bank in range(banks):
            columns = slice(bank * channels, (bank + 1) * channels)
            target.g2[:channels, columns].diagonal().fill_(1)

    target.a0.fill_(-4)

    length = hidden.shape[1]
    fit_dynamic = dynamic_init and length > 1 and (split is not None or banks > 1)
    identity = torch.eye(width, device=hidden.device).expand(q_heads, -1, -1)
    candidates = [(identity, identity)]
    if split is not None or fit_dynamic:
        q_fit, k_fit = (
            _fit_features(static[train], rotated[train])
            for static, rotated in zip(inputs, (qr, kr), strict=True)
        )
        kernel = q_fit @ k_fit.transpose(-1, -2)
        if torch.isfinite(kernel).all():
            left, singular, right = torch.linalg.svd(kernel, full_matrices=False)
            scale = singular.sqrt().unsqueeze(-2)
            candidates.append((left * scale, right.transpose(-1, -2) * scale))

    # Cache teacher outputs and fit controls from exact causal probabilities in small batches.
    causal = torch.ones(length, length, device=hidden.device, dtype=torch.bool).tril()
    features, probabilities = [], []
    mass_log = torch.zeros(q_heads * (width // size), device=hidden.device)
    for start in range(0, len(hidden), 2):
        part = slice(start, start + 2)
        query, key, value = qr[part], kr[part], v[part]
        probability = (query @ key.transpose(-1, -2) * source.scaling).masked_fill(
            ~causal, -torch.inf
        ).softmax(-1)
        features.append((probability @ value).transpose(1, 2).flatten(-2))
        train_rows = min(len(query), len(hidden[train]) - start)
        if train_rows > 0:
            q_feature, k_feature = (
                _feature(_split_heads(tensor[:train_rows], size)) for tensor in (query, key)
            )
            mass = (q_feature * k_feature.cumsum(2)).sum(-1)
            mass_log += mass.clamp_min(1e-30).log().sum((0, 2))
            if fit_dynamic:
                probabilities.append(_prefix_write_probability(probability[:train_rows]))
    scaffold.denominator_gauge = (mass_log / (len(hidden[train]) * length)).exp().repeat(banks)
    features = torch.cat(features)
    gated = features if gate is None else features * gate
    teacher = source.o_proj(gated.to(source.o_proj.weight))

    def assign_maps(indices):
        maps = tuple(torch.stack(items) for items in zip(
            *(candidates[index] for index in indices), strict=True
        ))
        for projection, mapping, weight in zip(
            (target.r_proj, target.k_proj), maps, weights, strict=True
        ):
            projection.weight.copy_((mapping.transpose(-1, -2) @ weight).flatten(0, 2))
        scaffold.q_map, scaffold.k_map = maps

    def batches(part):
        for start in range(part.start or 0, part.stop or len(hidden), 2):
            batch = slice(start, min(start + 2, part.stop or len(hidden)))
            raw, inputs = wkv_features(target, hidden[batch])
            yield batch, raw, inputs

    def affine_batches():
        for part, raw, _ in batches(train):
            group = F.group_norm(
                raw.reshape(-1, target.tmix_hidden_size).float(),
                target.num_heads, eps=target.g_norm.eps,
            )
            yield group, features[part].repeat(1, 1, banks), None

    def shortcut_batches():
        for part, raw, inputs in batches(train):
            yield *_readout_inputs(target, raw, *inputs), gated[part].repeat(1, 1, banks)

    def score(first_bank=0, stop_bank=1):
        squared_error = hidden.new_zeros((), dtype=torch.float32)
        for part, raw, inputs in batches(validation):
            _, actual = readout(target, raw, *inputs)
            actual = actual.unflatten(-1, (banks, channels))[..., first_bank:stop_bank, :]
            prediction = source.o_proj(actual.to(source.o_proj.weight))
            residual = prediction.float() - teacher[part].unsqueeze(-2).float()
            squared_error += residual.square().sum()
        return (squared_error / (
            (stop_bank - first_bank) * teacher[validation].float().square().sum().clamp_min(1e-12)
        )).item()

    def recall():
        if target.hidden_size < size:
            return 0.0
        metrics = evaluate_gqa_recall(
            target, (1024,), use_flash=hidden.is_cuda and hidden.dtype == torch.bfloat16,
            bank_width=channels,
        )
        return metrics.get("bank_0_recall_1024_hit_at_1", metrics["recall_1024_hit_at_1"])

    def fit_affine(first_bank):
        weight, bias = streaming_channel_affine(affine_batches())
        active = slice(first_bank * channels, None)
        target.g_norm.weight[active].copy_(weight[active])
        target.g_norm.bias[active].copy_(bias[active])

    def fit_shortcut(error, first_bank, stop_bank, *, protect_recall=False):
        if split is None:
            return error
        active = slice(first_bank * channels // size, stop_bank * channels // size)
        original = target.r_k[active].clone()
        fitted = _fit_shortcut(target, shortcut_batches())[active].to(target.r_k)
        if not torch.isfinite(fitted).all():
            return error
        target.r_k[active].copy_(fitted)
        candidate = score(first_bank, stop_bank)
        if candidate < error:
            if not protect_recall:
                return candidate
            after = recall()
            target.r_k[active].copy_(original)
            before = recall()
            if before < 0.5 or after >= before:
                target.r_k[active].copy_(fitted)
                return candidate
        target.r_k[active].copy_(original)
        return error

    def checkpoint():
        return {name: value.clone() for name, value in target.state_dict().items()}

    static, static_error, static_index = None, math.inf, 0
    for index in range(len(candidates) if split is not None else 1):
        assign_maps((index,) * banks)
        target.r_k.zero_()
        fit_affine(0)
        if accept is not None and not accept(target):
            # A large static mean can overwhelm the retrieval probe in the first group of heads.
            bias = target.g_norm.bias[:channels]
            original = bias.clone()
            for scale in (0.5, 0.25, 0.125, 0.0):
                bias.copy_(original * scale)
                if accept(target):
                    break
            else:
                bias.copy_(original)
        error = fit_shortcut(score(), 0, 1, protect_recall=True)
        if static is None or (error < static_error and (accept is None or accept(target))):
            static, static_error, static_index = checkpoint(), error, index
    target.load_state_dict(static)

    # In the widened model the first bank is the complete narrow static initializer.
    first_fast = int(banks > 1)
    static_indices = (static_index,) * banks
    if banks > 1 and len(candidates) > 1:
        static_indices = (static_index,) + tuple(
            (static_index + bank) % len(candidates) for bank in range(1, banks)
        )
    assign_maps(static_indices)
    if banks > 1:
        fit_affine(first_fast)
        fit_shortcut(score(first_fast, banks), first_fast, banks)
    static = checkpoint()

    best_beta = best_damping = best_write = dynamic_candidate_error = None
    centered_adopted = False
    best_indices, best_error = static_indices, static_error
    if fit_dynamic:
        # The initial prefixes have high diagonal mass even for uniform attention.
        start = min(32, length // 4) if length >= 8 else 1
        write_probability = torch.cat(probabilities).transpose(1, 2)
        alpha = (1 - write_probability[:, start:].flatten(0, 1)).clamp_min(1e-6)
        controls = hidden[train, start:].float().flatten(0, 1)
        w_basis = _control_basis(controls, target.w1.shape[1]).to(target.w1)
        a_basis = (
            w_basis[:, :target.a1.shape[1]] if target.a1.shape[1] <= w_basis.shape[1]
            else _control_basis(controls, target.a1.shape[1]).to(target.a1)
        )
        w_design = (controls @ w_basis.float()).tanh()
        a_design = controls @ a_basis.float()
        active = slice(first_fast * channels, None)
        target.w1.copy_(w_basis)
        target.a1.copy_(a_basis)
        target.r_k[first_fast * channels // size:].zero_()

        def copy_controls(bias, output, bias_parameter, projection):
            bias_parameter.flatten()[active].copy_(bias.repeat_interleave(width))
            projection[:, active].copy_(output.repeat_interleave(width, dim=-1))

        dynamic, dynamic_error = None, math.inf
        dynamic_indices = static_indices
        dynamic_beta = dynamic_damping = dynamic_write = dynamic_gain = None
        layouts = (static_indices,) if banks > 1 else tuple(
            (index,) for index in range(len(candidates))
        )
        # A narrow control fit can still seed the unused banks without a validation split.
        dampings, beta_scales, write_modes = (
            ((0.5,), (1.0,), (True,)) if split is None
            else ((0.2, 0.5, 1.0), (0.5, 1.0, 2.0), (False, True))
        )
        for indices in layouts:
            assign_maps(indices)
            key_norm = torch.cat([
                _linear_features(inputs[1][train, :, start:], mapping)
                .unflatten(-1, (-1, size)).norm(dim=-1)
                for mapping in scaffold.k_map[first_fast:]
            ], dim=1).transpose(1, 2).reshape(len(controls), -1)
            for damping in dampings:
                exponents = alpha.new_tensor(
                    [damping * 2**bank for bank in range(banks - first_fast)]
                )
                retention = alpha.unsqueeze(1).pow(exponents[None, :, None]).flatten(1)
                decay = (-retention.log() / target.config.decay_scale).clamp(1e-4, 0.99)
                w0, w2 = _fit_head_logits(w_design, decay, (retention * decay * (1 - decay)).sqrt())
                copy_controls(w0, w2, target.w0, target.w2)
                for beta_scale in beta_scales:
                    beta = (beta_scale * (1 - retention)).clamp(1e-3, 0.99)
                    erase = (retention * beta).clamp(1e-4, 0.99)
                    a0, a2 = _fit_head_logits(a_design, erase, (erase * (1 - erase)).sqrt())
                    copy_controls(a0, a2, target.a0, target.a2)
                    beta = beta.repeat_interleave(width // size, dim=-1)
                    erase = erase.repeat_interleave(width // size, dim=-1)
                    for use_erase in write_modes:
                        key = key_norm * erase if use_erase else key_norm
                        scale = (key * beta).sum(0) / key.square().sum(0).clamp_min(1e-12)
                        target.k_a.flatten()[active].fill_(int(use_erase))
                        target.v_proj.weight[active].copy_(
                            v_weight.repeat(banks - first_fast, 1)
                            * scale.repeat_interleave(size)[:, None]
                        )
                        fit_affine(first_fast)
                        error = score(first_fast, banks)
                        if error < dynamic_error:
                            dynamic, dynamic_error = checkpoint(), error
                            dynamic_indices, dynamic_beta = indices, beta_scale
                            dynamic_damping, dynamic_gain = damping, scale
                            dynamic_write = "erase_scaled" if use_erase else "value_scale"

        if dynamic is not None:
            target.load_state_dict(dynamic)
            assign_maps(dynamic_indices)
            # Center the write in the first adaptive bank using the previous teacher EMA.
            teacher_values = v[train].transpose(1, 2)
            mean = torch.zeros_like(teacher_values[:, 0])
            previous_means = []
            for probability, value in zip(
                write_probability.unbind(1), teacher_values.unbind(1), strict=True,
            ):
                previous_means.append(mean)
                mean = mean.lerp(value, probability.unsqueeze(-1))
            ema = torch.stack(previous_means[start:], dim=1).reshape(len(controls), -1)
            basis = w_basis.float()
            centered = v_weight.float() - least_squares(controls @ basis, ema) @ basis.T
            gain = dynamic_gain[:channels // size].repeat_interleave(size)
            target.v_proj.weight[first_fast * channels:(first_fast + 1) * channels].copy_(
                centered * gain[:, None]
            )
            fit_affine(first_fast)
            centered_error = score(first_fast, banks)
            centered_adopted = centered_error < dynamic_error
            if centered_adopted:
                dynamic_error = centered_error
            else:
                target.load_state_dict(dynamic)

            dynamic_error = fit_shortcut(dynamic_error, first_fast, banks)
            dynamic_candidate_error = dynamic_error
            adopted = (banks > 1 or dynamic_error < static_error) and (
                accept is None or accept(target)
            )
            if adopted and banks == 1:
                after = recall()
                dynamic = checkpoint()
                target.load_state_dict(static)
                before = recall()
                target.load_state_dict(dynamic)
                adopted = before < 0.5 or after >= before
            if adopted:
                best_error = score() if banks > 1 else dynamic_error
                best_indices, best_beta = dynamic_indices, dynamic_beta
                best_damping, best_write = dynamic_damping, dynamic_write
            else:
                target.load_state_dict(static)

    assign_maps(best_indices)
    return {
        "E3_bilinear_svd_adopted": bool(best_indices[0]),
        "E3_complementary_basis_adopted": len(set(best_indices)) > 1,
        "E4_static_affine_nmse": static_error,
        "E4_affine_nmse": best_error,
        "E4_11823_adopted": best_beta is not None,
        "E4_11823_decay_damping": best_damping,
        "E4_11823_candidate_nmse": dynamic_candidate_error,
        "E4_11823_beta_scale": best_beta,
        "E4_11823_write_mode": best_write,
        "E4_11823_centered_write_adopted": best_beta is not None and centered_adopted,
    }


def _absorb_gqa_readout(
    target, hidden, teacher_features, projection, v_first, batch_size, min_recall, split, banks,
):
    width = target.tmix_hidden_size // banks
    train, validation = slice(0, split), slice(split, len(hidden))

    def batches(part):
        for start in range(part.start, part.stop, batch_size):
            batch_part = slice(start, min(start + batch_size, part.stop))
            batch = hidden[batch_part]
            first = None if v_first is None else v_first[batch_part]
            raw, inputs = wkv_features(target, batch, first)
            expected = teacher_features(batch).repeat(1, 1, banks)
            yield batch, *_readout_inputs(target, raw, *inputs), expected

    validation_batches = tuple(batches(validation))
    expected_outputs = tuple(
        projection(data[-1][..., :width].to(projection.weight)).float()
        for data in validation_batches
    )
    projected_energy = sum(output.square().sum() for output in expected_outputs).clamp_min(1e-12)
    feature_energy = sum(data[-1][..., :width].square().sum() for data in validation_batches)
    feature_energy = feature_energy.clamp_min(1e-12)

    def error():
        per_bank = hidden.new_zeros(banks, dtype=torch.float32)
        projected = hidden.new_zeros((), dtype=torch.float32)
        for data, teacher in zip(validation_batches, expected_outputs, strict=True):
            _, group, rk, value, gate, expected = data
            actual = _boundary(target, group, rk, value) * gate
            per_bank += (actual - expected).reshape(-1, banks, width).square().sum((0, 2))
            output = target.o_proj(actual.to(target.o_proj.weight))
            projected += (output.float() - teacher).square().sum()
        return per_bank / feature_energy, (projected / projected_energy).item()

    def affine_batches():
        for _, group, rk, value, gate, expected in batches(train):
            yield group, expected - _shortcut(target, rk, value) * gate, gate

    gate_rows = target.g1.ne(0).any(0) | target.g2.ne(0).any(1)
    gate_basis = target.g1[:, gate_rows].contiguous()

    def gate_batches():
        for batch, group, rk, value, gate, expected in batches(train):
            shifted = batch + (F.pad(batch[:, :-1], (0, 0, 1, 0)) - batch) * target.x_g
            design = (shifted @ gate_basis).float().sigmoid()
            readout = _boundary(target, group, rk, value)
            residual = expected - readout * gate
            # Dampen inversion where the channel carries little information about its gate.
            scale = readout.square()
            damping = scale.mean((0, 1), keepdim=True).clamp_min(1e-8) * 0.1
            yield design.flatten(0, 1), (residual * readout / (scale + damping)).flatten(0, 1)

    def fit_gate():
        # Keep unused columns of g1 outside the fit, including their constant sigmoid responses.
        updated = target.g2.float().clone()
        updated[gate_rows] += streaming_least_squares(gate_batches()).T
        return (updated.T,)

    def fit_shortcut():
        return (_fit_shortcut(target, (data[1:] for data in batches(train))).flatten(),)

    distances = (1024,) if min_recall is None else (128, 256, 512, 1024)
    use_flash = hidden.is_cuda and hidden.dtype == torch.bfloat16

    def recall():
        return evaluate_gqa_recall(target, distances, use_flash=use_flash, bank_width=width)

    before_recall = recall() if target.hidden_size >= target.head_size else {}
    protected = []
    for bank in range(banks):
        keys = [
            f"bank_{bank}_recall_{distance}_hit_at_1" if banks > 1
            else f"recall_{distance}_hit_at_1" for distance in distances
        ]
        protected.append([
            key for key in keys if key in before_recall
            and (min_recall is not None or before_recall[key] >= 0.5)
        ])

    best, projected = error()
    active_banks = target.o_proj.weight.reshape(-1, banks, width).ne(0).any(dim=(0, 2)).tolist()
    metrics = {
        "pre_projection_before_nmse": best.mean().item(),
        "projected_nmse_before": projected,
    }
    fits = [
        ("g_norm", (target.g_norm.weight, target.g_norm.bias),
         lambda: streaming_channel_affine(affine_batches())),
        ("r_k", (target.r_k.flatten(),), fit_shortcut),
    ]
    if gate_basis.shape[1]:
        fits.append(("g2", (target.g2.T,), fit_gate))

    for name, parameters, fit in fits:
        old = [parameter.clone() for parameter in parameters]
        for parameter, value in zip(parameters, fit(), strict=True):
            parameter.copy_(value)
        candidate, _ = error()
        keep = (candidate < best).tolist()

        def restore(bank):
            channels = slice(bank * width, (bank + 1) * width)
            for parameter, original in zip(parameters, old, strict=True):
                parameter[channels].copy_(original[channels])
            keep[bank] = False

        for bank, improved in enumerate(keep):
            if not improved:
                restore(bank)
        if any(keep[bank] and keys for bank, keys in enumerate(protected)):
            candidate_recall = recall()
            for bank, keys in enumerate(protected):
                if keep[bank] and any(
                    candidate_recall[key] < max(before_recall[key], min_recall or 0) for key in keys
                ):
                    restore(bank)

        candidate, candidate_projected = error()
        if not candidate_projected <= projected:
            for bank, active in enumerate(active_banks):
                if keep[bank] and active:
                    restore(bank)
            candidate, candidate_projected = error()

        best, projected = candidate, candidate_projected
        metrics[f"{name}_validation_nmse"] = best.mean().item()
        metrics[f"{name}_projected_validation_nmse"] = projected
        metrics[f"{name}_adopted_banks"] = [bank for bank, adopted in enumerate(keep) if adopted]

    metrics["pre_projection_after_nmse"] = best.mean().item()
    metrics["projected_nmse_after_readout"] = projected
    return metrics


@torch.no_grad()
def evaluate_gqa_recall(
    target, distances=(128, 256, 512, 1024), *, use_flash=False, verify_reference=False,
    bank_width=None,
):
    """Probe deterministic feature-space retrieval with live decay, erase and readout."""
    attn = getattr(target, "canonical", target)
    hybrid = isinstance(attn, HybridSwaRwkvAttention)
    device, width, heads = attn.w0.device, attn.head_size, attn.num_heads
    metrics = {}
    read_weights = attn.r_proj.weight.float().reshape(heads, width, -1)
    kv_heads = getattr(attn, "num_kv_heads", heads)
    key_weights = attn.k_proj.weight.float().reshape(kv_heads, width, -1)
    if kv_heads != heads:
        key_weights = key_weights.repeat_interleave(heads // kv_heads, dim=0)
    r_k = attn.r_k.float()
    if isinstance(attn, GaugeRwkvAttention):
        r_k = r_k * attn.r_scale
    # Round-trip the requested codes through the fitted projection subspaces.
    q_space = read_weights @ torch.linalg.pinv(read_weights, rtol=1e-4)
    k_space = key_weights @ torch.linalg.pinv(key_weights, rtol=1e-4)
    for distance in distances:
        length = distance + 16
        positions = torch.arange(length, device=device)
        bank_heads = heads if bank_width is None else bank_width // width
        codes = ((torch.arange(heads, device=device) % bank_heads) * 7 + 3) % width
        distractors = (codes[None] + 1 + positions[:, None] % (width - 1)) % width
        distractors[15] = codes
        q = F.one_hot(codes, width).float()[None, None].expand(1, length, -1, -1)
        k = F.one_hot(distractors, width).float()[None]
        q = (q_space @ q.unsqueeze(-1)).squeeze(-1)
        k = (k_space @ k.unsqueeze(-1)).squeeze(-1)
        v = torch.zeros_like(k)
        v[..., 1] = 1
        v[:, 15, :, 1] = 0
        v[:, 15, :, 0] = 1
        controls = torch.randn(
            1, length, attn.hidden_size, generator=torch.Generator().manual_seed(4096 + distance)
        ).to(device=device, dtype=attn.r_proj.weight.dtype)
        if hybrid:
            # Apply the live query and write adaptations to the probe's synthetic codes.
            q = attn._far_query(q)
            _, w_lr, _, _, a_lr, gate, _, _ = attn._project_wkv(
                *_shift_inputs(attn, controls, None), None,
            )
            logits = (w_lr @ attn.w2).to(controls.dtype)
            gate = gate.to(controls.dtype)
        else:
            _, logits, _, _, _, _, gate, _ = prepare_wkv(attn, controls, None)
        rate = (
            attn.a0.flatten().float() + (controls.to(attn.a1.dtype) @ attn.a1 @ attn.a2).float()
        ).sigmoid()
        direction = F.normalize(k * attn.k_k.float().reshape(heads, width), dim=-1)
        rate = rate.reshape_as(k)
        k = k * (1 + (rate - 1) * attn.k_a.float().reshape(heads, width))
        if hybrid:
            k = attn._gate_write(k, w_lr, a_lr)
        decay_bias = attn.w0.flatten()
        left, right = -direction, direction * rate
        if use_flash:
            backend = load_flash_rwkv2()
            tensors = tuple(
                x.to(torch.bfloat16) for x in (q, logits.reshape_as(k), k, v, left, right)
            )
            raw = (
                backend.pretrain_tmix_wkv7_recurrent_bf16(
                    *(x.flatten(-2).contiguous() for x in tensors),
                    head_size=width,
                    decay_bias=decay_bias,
                    decay_scale=attn.config.decay_scale,
                )
                .reshape_as(v)
                .float()
            )
            if verify_reference:
                rq, state_logits, rk, rv, rl, rr = tensors
                reference_decay = -attn.config.decay_scale * (
                    state_logits.flatten(-2).float() + decay_bias.float()
                ).sigmoid().reshape_as(rk)
                reference, _ = dplr_scan(rq, rk, rv, rl, rr, reference_decay)
                metrics[f"flash_reference_{distance}_nmse"] = nmse(raw, reference)
        else:
            decay = -attn.config.decay_scale * (logits.float() + decay_bias.float()).sigmoid()
            decay = decay.reshape_as(k)
            raw = dplr_scan(q, k, v, left, right, decay)[0]
        norm = attn.g_norm(
            raw[:, -1].flatten(-2).to(attn.g_norm.weight)
        ).reshape(1, heads, width).float()
        shortcut = 0
        if not hybrid or attn.recurrent_shortcut:
            shortcut = (q[:, -1] * k[:, -1] * r_k).sum(-1, keepdim=True) * v[:, -1]
        recalled = (norm + shortcut) * gate[:, -1].reshape_as(norm)
        hit = recalled[..., 0] > recalled[..., 1:].amax(-1)
        metrics[f"recall_{distance}_hit_at_1"] = hit.float().mean().item()
        if bank_width is not None and bank_width < attn.tmix_hidden_size:
            for bank, bank_hits in enumerate(hit.split(bank_width // width, dim=-1)):
                metrics[f"bank_{bank}_recall_{distance}_hit_at_1"] = bank_hits.float().mean().item()
        teacher_scores = 100.0 * (distractors == codes).T.float()
        teacher_values = teacher_scores.softmax(-1).unsqueeze(-1) * v[0].transpose(0, 1)
        teacher_hit = teacher_values.sum(1).argmax(-1) == 0
        metrics[f"teacher_recall_{distance}_hit_at_1"] = teacher_hit.float().mean().item()
    return metrics


def require_gqa_acceptance(recall_metrics, min_recall=0.9):
    """Require finite metrics and the configured hit rate for the retrieval bank."""
    if not 0.0 <= min_recall <= 1.0:
        raise ValueError("minimum GQA recall must be in [0, 1]")
    recall_prefix = "bank_0_recall_" if any(
        name.startswith("bank_0_recall_") for name in recall_metrics
    ) else "recall_"
    if not any(name.startswith(recall_prefix) for name in recall_metrics):
        raise ValueError("GQA acceptance requires student recall metrics")
    failures = {
        name: value
        for name, value in recall_metrics.items()
        if not math.isfinite(value)
        or (name.startswith(recall_prefix) and value < min_recall)
        or (name.startswith("flash_reference_") and value > 1e-3)
    }
    if failures:
        raise ValueError(f"GQA acceptance failed (minimum recall {min_recall:g}): {failures}")


class GQA2RWKVSurgeon(TmixSurgeon[nn.Module, GQAScaffoldTimeMix]):
    scaffold_type = GQAScaffoldTimeMix

    def __init__(
        self, *, decay_scale=math.exp(-0.5), target_config=None, layer_idx=None, min_recall=None,
        dynamic_init=True, frontend_kwargs=None,
    ):
        self.decay_scale = decay_scale
        self.target_config = target_config
        self.layer_idx = layer_idx
        self.min_recall = min_recall
        self.dynamic_init = dynamic_init
        self.frontend_kwargs = frontend_kwargs or {}

    def _accept_recall(self, target):
        use_flash = target.r_proj.weight.is_cuda and target.r_proj.weight.dtype == torch.bfloat16
        metrics = evaluate_gqa_recall(target, use_flash=use_flash, bank_width=target.gqa_bank_width)
        try:
            require_gqa_acceptance(metrics, self.min_recall)
        except ValueError:
            return False
        return True

    def step0_load_architecture(self, source):
        heads, kv_heads, width = _geometry(source)
        if heads % kv_heads or width not in (128, 256):
            raise ValueError("GQA surgery requires integral head grouping and width 128 or 256")
        if any(
            layer.bias is not None
            for layer in (source.q_proj, source.k_proj, source.v_proj, source.o_proj)
        ):
            raise ValueError("GQA projection bias cannot be absorbed into bias-free RWKV")
        cfg = self.target_config or RwkvConfig(
            hidden_size=source.q_proj.in_features,
            tmix_hidden_size=heads * width,
            head_size=width,
            decay_scale=self.decay_scale,
            gate_low_rank_dim=heads * width,
        )
        if (
            cfg.tmix_hidden_size < heads * width
            or cfg.tmix_hidden_size % (heads * width)
            or cfg.head_size not in (128, width)
        ):
            raise ValueError("RWKV requires whole GQA banks with 128-wide or source heads")
        idx = source.layer_idx if self.layer_idx is None else self.layer_idx
        if self.frontend_kwargs:
            if cfg.tmix_hidden_size != heads * width or cfg.head_size != width:
                raise ValueError("The GQA frontend requires one bank with the source head geometry")
            frontend = {"num_kv_heads": kv_heads} | self.frontend_kwargs | {
                "attn_scaling": source.scaling,
            }
            target = HybridSwaRwkvAttention(cfg, idx, **frontend).to(source.q_proj.weight)
            for name, parameter in target.named_parameters():
                if name not in {"g1", "g2"} and not name.endswith("_proj.weight"):
                    parameter.data = parameter.data.float()
        else:
            target = GaugeRwkvAttention(cfg, idx).to(source.q_proj.weight)
        target.gqa_bank_width = source.o_proj.in_features
        return ArchitectureSpec(type(source), target, source.config, cfg)

    @torch.no_grad()
    def step1_math_init(self, source, spec, calibration=None):
        target = spec.target
        scaffold = self.scaffold_type(source, target)
        assigned = initialize_controls(target)
        hidden = default_calibration(source, calibration, target.hidden_size)
        if isinstance(target, HybridSwaRwkvAttention):
            metrics = _fit_frontend(
                source, target, hidden, scaffold, dynamic_init=self.dynamic_init,
                min_recall=self.min_recall,
            )
        else:
            metrics = _fit_gqa(
                source, target, hidden, scaffold, dynamic_init=self.dynamic_init,
                accept=self._accept_recall if self.min_recall is not None else None,
            )
        assigned.update(f"{name}_proj.weight" for name in "rkvo")
        return SurgeryState(scaffold, assigned, reports=[ErrorReport("math_init", metrics)])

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
        def teacher(hidden):
            return exact_gqa_attention(source, hidden, rotary=state.module.rotary)

        return self._distill_scaffold(
            state,
            teacher,
            batch_iter,
            steps=steps,
            config=config,
            val_iter=val_iter,
            lambdas=lambdas,
            accept=self._accept_recall if self.min_recall is not None else None,
            sharded=sharded,
        )

    @torch.no_grad()
    def step3_absorb_error(
        self, state, source, calibration=None, *, v_first=None, batch_size=2,
        reference_calibration=None,
    ):
        target = state.module.canonical
        if isinstance(target, HybridSwaRwkvAttention):
            if calibration is not None and (
                not target.sliding_window_size or calibration.shape[1] > target.recurrent_start
            ):
                split = calibration_fit_split(calibration, target.hidden_size)
                if split is not None:
                    teacher = tuple(_frontend_targets(
                        source, calibration, state.module.rotary,
                        target.sliding_window_size, target.attention_sink_size,
                        eviction_only=target.recurrent_on_eviction, target=target,
                    ))
                    before, _, after = _fit_frontend_readout(
                        target, calibration, teacher, split - split % 2, v_first,
                        _frontend_recall_guard(target, self.min_recall),
                    )
                    state.reports.append(ErrorReport("absorb_readout", {
                        "frontend_far_nmse_before": before, "frontend_far_nmse_after": after,
                    }))
            return SurgeryState(target, state.assigned_keys, "absorb_error", state.reports)
        if calibration is not None:

            def teacher_features(hidden):
                return _exact_features(source, hidden, state.module.rotary)

            def teacher(hidden):
                return source.o_proj(teacher_features(hidden).to(source.o_proj.weight))

            width = source.o_proj.in_features
            split = calibration_fit_split(calibration, width)
            metrics = {}
            if split is not None:
                metrics = _absorb_gqa_readout(
                    target, calibration, teacher_features, source.o_proj, v_first, batch_size,
                    self.min_recall, split, state.module.banks,
                )
            active_width = (
                width if state.module.banks > 1 and not target.o_proj.weight[:, width:].any()
                else None
            )
            # Compare both activation distributions without using the outer holdout.
            reference_hidden = None
            if (
                split is not None and reference_calibration is not None
                and not torch.equal(calibration, reference_calibration)
            ):
                reference_hidden = reference_calibration
            output_metrics = absorb_output_residual(
                target,
                calibration,
                teacher,
                v_first=v_first,
                batch_size=batch_size,
                validation_split=split,
                active_width=active_width,
                reference_hidden=reference_hidden,
            )
            if metrics:
                metrics["projected_fit_reference_prefix"] = reference_hidden is not None
                state.reports.append(
                    ErrorReport("absorb_readout", metrics | (output_metrics or {}))
                )
        return SurgeryState(target, state.assigned_keys, "absorb_error", state.reports)

    def step4_blockwise_distill(self, state, source_block, target_block=None, cache=None, **kwargs):
        accept = self._accept_recall if self.min_recall else None
        return super().step4_blockwise_distill(
            state, source_block, target_block, cache, accept=accept, **kwargs
        )

    @torch.no_grad()
    def step5_collect_metrics(
        self, source, candidate, calibration=None, *, sharded=False, **kwargs,
    ):
        hidden = default_calibration(source, calibration, source.q_proj.in_features)
        if sharded and not len(hidden):
            return ErrorReport.from_tensors(
                "final", hidden, hidden, prefix="tmix_", distributed=True,
            )
        rotary = _rotary_embedding(source)
        if rotary is not None:
            rotary.to(hidden.device)
        if candidate is None and self.frontend_kwargs:
            state = self.step1_math_init(source, self.step0_load_architecture(source), hidden)
            report = self.step5_collect_metrics(source, state.module.canonical, hidden, **kwargs)
            report.metrics.update(state.reports[0].metrics)
            return report
        if candidate is not None:
            actual, teacher = zip(*(
                (rwkv_forward(candidate, batch)[0], exact_gqa_attention(
                    source, batch, rotary=rotary,
                )) for batch in hidden.split(2)
            ), strict=True)
            report = ErrorReport.from_tensors(
                "final", torch.cat(actual), torch.cat(teacher), prefix="tmix_", distributed=sharded,
            )
            if kwargs.get("recall_distances"):
                report.metrics.update(evaluate_gqa_recall(candidate, kwargs["recall_distances"]))
            return report
        q, k, qn, kn, qr, kr, v, gate = _parts(source, hidden, rotary)
        teacher = _project_output(source, _exact(qr, kr, v, scaling=source.scaling), gate)
        state = self.step1_math_init(source, self.step0_load_architecture(source), hidden)
        attn = state.module.canonical
        decay = math.exp(
            -attn.config.decay_scale * torch.sigmoid(attn.w0.float().flatten()[0]).item()
        )
        q_split, k_split, v_split = (_split_heads(part, attn.head_size) for part in (qr, kr, v))
        q_features, k_features = _feature(q_split), _feature(k_split)
        numerator, denominator = _linear_attention(q_features, k_features, v_split)
        replacement = _normalized_heads(
            numerator.repeat(1, state.module.banks, 1, 1), attn, affine=True,
        )
        q_static, k_static = q, k
        if hasattr(source, "q_norm"):
            q_gain = (q.square().mean(-1) + source.q_norm.eps).sqrt()
            k_gain = (k.square().mean(-1) + source.k_norm.eps).sqrt()
            q_static = (
                q * _gamma(source, "q_norm") / geometric_mean(q_gain, (0, 2))[None, :, None, None]
            )
            k_static = (
                k * _gamma(source, "k_norm") / geometric_mean(k_gain, (0, 2))[None, :, None, None]
            )
        if rotary is not None:
            positions = torch.arange(hidden.shape[1], device=hidden.device)[None]
            q_static, k_static = apply_rotary_pos_emb(
                q_static, k_static, *rotary(hidden, positions)
            )
        q_fit = _fit_features(q_split, q_features)
        k_fit = _fit_features(k_split, k_features)
        q_linear, k_linear = _linear_features(q_split, q_fit), _linear_features(k_split, k_fit)
        linear_num, linear_den = _linear_attention(q_linear, k_linear, v_split)
        linear_den = torch.where(linear_den < 0, -1.0, 1.0) * linear_den.abs().clamp_min(1e-12)
        metrics = {
            "E0_linear_attention": nmse(
                _project_output(source, numerator / denominator, gate), teacher
            ),
            "E1_remove_rope": nmse(
                _project_output(source, _exact(qn, kn, v, scaling=source.scaling), gate), teacher
            ),
            "E2_remove_qk_norm": nmse(
                _project_output(
                    source, _exact(q_static, k_static, v, scaling=source.scaling), gate
                ),
                teacher,
            ),
            "E3_linear_q_nmse": nmse(q_linear, q_features),
            "E3_linear_k_nmse": nmse(k_linear, k_features),
            "E3_linearize_features": nmse(
                _project_output(source, linear_num / linear_den, gate), teacher
            ),
            "E4_remove_denominator": nmse(
                _project_output(
                    source, torch.stack(replacement.chunk(state.module.banks, dim=1)).mean(0), gate,
                ), teacher,
            ),
            "E5_decay": nmse(
                _project_output(
                    source, _exact(qr, kr, v, scaling=source.scaling, retention=decay), gate
                ),
                teacher,
            ),
        }
        metrics.update(state.reports[0].metrics)
        return ErrorReport("audit", metrics)
