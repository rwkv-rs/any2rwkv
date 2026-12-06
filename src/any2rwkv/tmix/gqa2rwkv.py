"""Grouped-query softmax attention to RWKV-7 TimeMix."""

from __future__ import annotations

import math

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
    streaming_channel_affine,
    streaming_least_squares,
)
from ..utils.metrics import ErrorReport, nmse
from ..utils.protocols import ArchitectureSpec, DistillConfig, SurgeryState
from .base import (
    GaugeRwkvAttention,
    TmixSurgeon,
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
            return rwkv_forward(target, hidden, v_first)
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
    basis = torch.linalg.qr(covariance @ probe, mode="reduced").Q
    _, vectors = torch.linalg.eigh(basis.T @ covariance @ basis)
    basis = (basis @ vectors[:, -columns:]).flip(1)
    scale = (inputs @ basis).square().mean(0).sqrt().clamp_min(1e-4)
    return F.pad(basis / scale * 0.5, (0, rank - columns))


def _fit_head_logits(design, probability, weight):
    design = F.pad(design, (1, 0), value=1)
    rows = weight.T.unsqueeze(-1)
    fit = streaming_least_squares([(design[None] * rows, probability.T.logit()[..., None] * rows)])
    return fit[:, 0, 0], fit[:, 0, 1:].T


def _fit_gqa(source, target, hidden, scaffold, *, dynamic_init, accept):
    q_heads, kv_heads, width = _geometry(source)
    repeats = q_heads // kv_heads
    banks, size = scaffold.banks, target.head_size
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

    target.v_proj.weight.copy_(v_weight.flatten(0, 1).repeat(banks, 1))
    target.o_proj.weight.copy_(source.o_proj.weight.repeat(1, banks) / banks)
    if gate is not None:
        channels = q_heads * width
        if target.g1.shape[1] < channels:
            raise ValueError("The GQA sigmoid gate requires at least one source bank of gate rank")
        gate_banks = min(banks, target.g1.shape[1] // channels)
        target.g2.zero_()
        for bank in range(banks):
            rows = slice((bank % gate_banks) * channels, (bank % gate_banks + 1) * channels)
            columns = slice(bank * channels, (bank + 1) * channels)
            target.g1[:, rows].copy_(q_weight[:, width:].reshape(channels, -1).T)
            target.g2[rows, columns].diagonal().fill_(1)

    target.a0.fill_(-4)
    generator = torch.Generator().manual_seed(42)
    for matrix in (target.w1, target.a1):
        matrix.copy_(torch.randn(matrix.shape, generator=generator, dtype=torch.float32) * 0.01)

    identity = torch.eye(width, device=hidden.device).expand(q_heads, -1, -1)
    candidates = [(identity, identity)]
    if split is not None:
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
    length = hidden.shape[1]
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
            if dynamic_init and split is not None:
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

    def affine_batches():
        for start in range(0, len(hidden[train]), 2):
            part = slice(start, min(start + 2, len(hidden[train])))
            raw, _ = wkv_features(target, hidden[part])
            group = F.group_norm(
                raw.reshape(-1, target.tmix_hidden_size).float(),
                target.num_heads, eps=target.g_norm.eps,
            )
            yield group, features[part].repeat(1, 1, banks), None

    def score():
        squared_error = hidden.new_zeros((), dtype=torch.float32)
        for start in range(0 if split is None else split, len(hidden), 2):
            part = slice(start, start + 2)
            raw, inputs = wkv_features(target, hidden[part])
            prediction, _ = readout(target, raw, *inputs)
            squared_error += (prediction.float() - teacher[part].float()).square().sum()
        return (squared_error / teacher[validation].float().square().sum().clamp_min(1e-12)).item()

    best, best_error = None, math.inf
    best_indices, best_beta, best_write = None, None, None
    best_gain = None
    centered_adopted = False

    def try_candidate(indices, beta_scale=None, write_mode=None, gain=None):
        nonlocal best, best_error, best_indices, best_beta, best_write, best_gain
        assign_maps(indices)
        affine = streaming_channel_affine(affine_batches())
        target.g_norm.weight.copy_(affine[0])
        target.g_norm.bias.copy_(affine[1])
        error = score()
        if best is None or (
            math.isfinite(error) and error < best_error and (accept is None or accept(target))
        ):
            best = {name: value.clone() for name, value in target.state_dict().items()}
            best_error = error
            best_indices, best_beta, best_write = indices, beta_scale, write_mode
            best_gain = gain
            return True
        return False

    for index in range(len(candidates)):
        try_candidate((index,) * banks)
    static_error = best_error
    static_indices = best_indices

    if probabilities and length > 1:
        # The first prefix has p=1 by definition and carries no retention information.
        write_probability = torch.cat(probabilities).transpose(1, 2)
        alpha = (1 - write_probability[:, 1:].flatten(0, 1)).clamp_min(1e-6)
        exponents = alpha.new_tensor([1.0] + [0.25 ** bank for bank in range(1, banks)])
        retention = alpha.unsqueeze(1).pow(exponents[None, :, None]).flatten(1)
        decay = (-retention.log() / target.config.decay_scale).clamp(1e-4, 0.99)
        controls = hidden[train, 1:].float().flatten(0, 1)
        w_basis = _control_basis(controls, target.w1.shape[1]).to(target.w1)
        a_basis = (
            w_basis[:, :target.a1.shape[1]] if target.a1.shape[1] <= w_basis.shape[1]
            else _control_basis(controls, target.a1.shape[1]).to(target.a1)
        )
        w0, w2 = _fit_head_logits(
            (controls @ w_basis.float()).tanh(), decay,
            (retention * decay * (1 - decay)).sqrt(),
        )
        a_design = controls @ a_basis.float()
        a_decay = (1 - retention)
        layouts = [static_indices]
        if len(candidates) > 1 and banks > 1:
            layouts.append((static_indices[0],) + (1 - static_indices[0],) * (banks - 1))
        else:
            layouts.extend((index,) * banks for index in range(len(candidates))
                           if index != static_indices[0])
        def copy_controls(bias, output, names):
            getattr(target, names[0]).copy_(bias.repeat_interleave(width).reshape_as(target.w0))
            getattr(target, names[1]).copy_(output.repeat_interleave(width, dim=-1))

        for indices in layouts:
            assign_maps(indices)
            key_norm = torch.cat([
                _linear_features(inputs[1][train, :, 1:], mapping)
                .unflatten(-1, (-1, size)).norm(dim=-1)
                for mapping in scaffold.k_map.unbind(0)
            ], dim=1).transpose(1, 2).reshape(-1, target.num_heads)
            target.w1.copy_(w_basis)
            target.a1.copy_(a_basis)
            copy_controls(w0, w2, ("w0", "w2"))
            for beta_scale in (0.5, 1.0, 2.0):
                beta = (beta_scale * a_decay).clamp(1e-3, 0.99)
                erase = (retention * beta).clamp(1e-4, 0.99)
                a0, a2 = _fit_head_logits(a_design, erase, (erase * (1 - erase)).sqrt())
                copy_controls(a0, a2, ("a0", "a2"))
                beta = beta.repeat_interleave(width // size, dim=-1)
                erase = erase.repeat_interleave(width // size, dim=-1)
                for write_mode in ("value_scale", "erase_scaled"):
                    # Align the norm of the RWKV write key with beta times a unit key.
                    use_erase = write_mode == "erase_scaled"
                    key = key_norm * erase if use_erase else key_norm
                    scale = (key * beta).sum(0) / key.square().sum(0).clamp_min(1e-12)
                    target.k_a.fill_(int(use_erase))
                    target.v_proj.weight.copy_(
                        v_weight.flatten(0, 1).repeat(banks, 1)
                        * scale.repeat_interleave(size)[:, None]
                    )
                    try_candidate(indices, beta_scale, write_mode, scale)

        if best_beta is not None:
            target.load_state_dict(best)
            # RWKV banks are independent. Regress the previous teacher value EMA
            # onto the current input for the centered write in the first bank.
            teacher_values = v[train].transpose(1, 2)
            mean = torch.zeros_like(teacher_values[:, 0])
            previous_means = []
            for probability, value in zip(
                write_probability.unbind(1), teacher_values.unbind(1), strict=True,
            ):
                previous_means.append(mean)
                mean = mean.lerp(value, probability.unsqueeze(-1))
            ema = torch.stack(previous_means[1:], dim=1).reshape(len(controls), -1)
            basis = w_basis.float()
            mean_projection = least_squares(controls @ basis, ema) @ basis.T
            centered = v_weight.flatten(0, 1).float() - mean_projection
            gain = best_gain[:q_heads * (width // size)].repeat_interleave(size)
            target.v_proj.weight[:q_heads * width].copy_(centered * gain[:, None])
            centered_adopted = try_candidate(best_indices, best_beta, best_write, best_gain)

    target.load_state_dict(best)
    assign_maps(best_indices)
    return {
        "E3_bilinear_svd_adopted": bool(best_indices[0]),
        "E3_complementary_basis_adopted": len(set(best_indices)) > 1,
        "E4_static_affine_nmse": static_error,
        "E4_affine_nmse": best_error,
        "E4_11823_adopted": best_beta is not None,
        "E4_11823_beta_scale": best_beta,
        "E4_11823_write_mode": best_write,
        "E4_11823_centered_write_adopted": centered_adopted,
    }


def _absorb_gqa_readout(target, hidden, teacher_features, v_first, batch_size, min_recall):
    split = calibration_fit_split(hidden, max(target.g2.shape))
    if split is None:
        return {}
    shape = (target.num_heads, target.head_size)
    train, validation = slice(0, split), slice(split, len(hidden))

    def batches(part):
        for start in range(part.start, part.stop, batch_size):
            batch_part = slice(start, min(start + batch_size, part.stop))
            batch = hidden[batch_part]
            first = None if v_first is None else v_first[batch_part]
            raw, (r, k, v, gate) = wkv_features(target, batch, first)
            group = F.group_norm(
                raw.reshape(-1, target.tmix_hidden_size).float(),
                target.num_heads,
                eps=target.g_norm.eps,
            ).reshape_as(gate)
            rk = (r.float() * k.float()).unflatten(-1, shape)
            expected = teacher_features(batch)
            expected = expected.repeat(1, 1, target.tmix_hidden_size // expected.shape[-1])
            yield batch, group, rk, v.float(), gate.float(), expected

    def shortcut(rk, value):
        return (
            (rk * target.r_k.float())
            .sum(-1, keepdim=True)
            .mul(value.unflatten(-1, shape))
            .flatten(-2)
        )

    def boundary(group, rk, value):
        affine = group * target.g_norm.weight.float() + target.g_norm.bias.float()
        return affine + shortcut(rk, value)

    def error():
        squared_errors, energies = [], []
        for _, group, rk, value, gate, expected in batches(validation):
            squared_errors.append((boundary(group, rk, value) * gate - expected).square().sum())
            energies.append(expected.square().sum())
        return (sum(squared_errors) / sum(energies).clamp_min(1e-12)).item()

    def affine_batches():
        for _, group, rk, value, gate, expected in batches(train):
            yield group, expected - shortcut(rk, value) * gate, gate

    def shortcut_batches():
        for _, group, rk, value, gate, expected in batches(train):
            gated_value = (value * gate).reshape(-1, *shape).transpose(0, 1)
            rows = gated_value.square().sum(-1, keepdim=True).clamp_min(1e-12).sqrt()
            residual = expected - boundary(group, rk, value) * gate
            residual = residual.reshape(-1, *shape).transpose(0, 1)
            yield (
                rk.reshape(-1, *shape).transpose(0, 1) * rows,
                ((gated_value * residual).sum(-1, keepdim=True) / rows),
            )

    def gate_batches():
        for batch, group, rk, value, gate, expected in batches(train):
            shifted = batch + (F.pad(batch[:, :-1], (0, 0, 1, 0)) - batch) * target.x_g
            design = (shifted @ target.g1).float().sigmoid()
            readout = boundary(group, rk, value)
            residual = expected - readout * gate
            # Dampen inversion where the channel carries little information about its gate.
            scale = readout.square()
            damping = scale.mean((0, 1), keepdim=True).clamp_min(1e-8) * 0.1
            yield design.flatten(0, 1), (residual * readout / (scale + damping)).flatten(0, 1)

    parameters = (target.g_norm.weight, target.g_norm.bias, target.r_k, target.g2)
    originals = [parameter.clone() for parameter in parameters]
    baseline = best = error()
    metrics = {"pre_projection_before_nmse": baseline}
    fits = (
        ("g_norm", parameters[:2], lambda: streaming_channel_affine(affine_batches())),
        (
            "r_k",
            (target.r_k,),
            lambda: (target.r_k.float() + streaming_least_squares(shortcut_batches()).squeeze(1),),
        ),
        (
            "g2",
            (target.g2,),
            lambda: (target.g2.float() + streaming_least_squares(gate_batches()).T,),
        ),
    )
    for name, weights, fit in fits:
        old = [weight.clone() for weight in weights]
        values = [value.to(weight) for value, weight in zip(fit(), weights, strict=True)]
        candidate = math.inf
        if all(torch.isfinite(value).all() for value in values):
            for weight, value in zip(weights, values, strict=True):
                weight.copy_(value)
            candidate = error()
        if math.isfinite(candidate) and candidate < best:
            best = candidate
        else:
            for weight, value in zip(weights, old, strict=True):
                weight.copy_(value)
        metrics[f"{name}_validation_nmse"] = best

    if best < baseline and target.hidden_size >= target.head_size:
        use_flash = hidden.is_cuda and hidden.dtype == torch.bfloat16
        distances = (1024,) if min_recall is None else (128, 256, 512, 1024)
        candidate = evaluate_gqa_recall(target, distances, use_flash=use_flash)
        fitted = [parameter.clone() for parameter in parameters]
        for parameter, original in zip(parameters, originals, strict=True):
            parameter.copy_(original)
        before = evaluate_gqa_recall(target, distances, use_flash=use_flash)

        def preserves_recall(metrics):
            return all(
                metrics[name] >= max(value, min_recall or 0)
                for name, value in before.items()
                if name.startswith("recall_")
            )

        if preserves_recall(candidate):
            for parameter, value in zip(parameters, fitted, strict=True):
                parameter.copy_(value)
        else:
            # Retain improvements from the normalization and shortcut when the gate lowers recall.
            for parameter, value in zip(parameters[:3], fitted[:3], strict=True):
                parameter.copy_(value)
            candidate = evaluate_gqa_recall(target, distances, use_flash=use_flash)
            if not preserves_recall(candidate):
                for parameter, original in zip(parameters[:3], originals[:3], strict=True):
                    parameter.copy_(original)
            best = error()
    metrics["pre_projection_after_nmse"] = best
    return metrics


@torch.no_grad()
def evaluate_gqa_recall(
    target, distances=(128, 256, 512, 1024), *, use_flash=False, verify_reference=False
):
    """Probe deterministic feature-space retrieval with live decay, erase and readout."""
    attn = getattr(target, "canonical", target)
    device, width, heads = attn.w0.device, attn.head_size, attn.num_heads
    metrics = {}
    read_weights = attn.r_proj.weight.float().reshape(heads, width, -1)
    key_weights = attn.k_proj.weight.float().reshape_as(read_weights)
    r_k = attn.r_k.float()
    if isinstance(attn, GaugeRwkvAttention):
        r_k = r_k * attn.r_scale
    # Round-trip the requested codes through the fitted projection subspaces.
    q_space = read_weights @ torch.linalg.pinv(read_weights, rtol=1e-4)
    k_space = key_weights @ torch.linalg.pinv(key_weights, rtol=1e-4)
    for distance in distances:
        length = distance + 16
        positions = torch.arange(length, device=device)
        codes = (torch.arange(heads, device=device) * 7 + 3) % width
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
        ).to(device=device, dtype=attn.w0.dtype)
        _, logits, _, _, _, _, gate, _ = prepare_wkv(attn, controls, None)
        rate = (attn.a0.flatten().float() + (controls @ attn.a1 @ attn.a2).float()).sigmoid()
        direction = F.normalize(k * attn.k_k.float().reshape(heads, width), dim=-1)
        rate = rate.reshape_as(k)
        k = k * (1 + (rate - 1) * attn.k_a.float().reshape(heads, width))
        logits = logits.float() + attn.w0.flatten().float()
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
                    decay_scale=attn.config.decay_scale,
                )
                .reshape_as(v)
                .float()
            )
            if verify_reference:
                rq, state_logits, rk, rv, rl, rr = tensors
                reference_decay = -attn.config.decay_scale * state_logits.float().sigmoid()
                reference, _ = dplr_scan(rq, rk, rv, rl, rr, reference_decay)
                metrics[f"flash_reference_{distance}_nmse"] = nmse(raw, reference)
        else:
            decay = -attn.config.decay_scale * logits.sigmoid().reshape_as(k)
            raw = dplr_scan(q, k, v, left, right, decay)[0]
        norm = attn.g_norm(raw[:, -1].flatten(-2).to(attn.w0)).reshape(1, heads, width).float()
        shortcut = (q[:, -1] * k[:, -1] * r_k).sum(-1, keepdim=True) * v[:, -1]
        recalled = (norm + shortcut) * gate[:, -1].reshape_as(norm)
        hit = recalled[..., 0] > recalled[..., 1:].amax(-1)
        metrics[f"recall_{distance}_hit_at_1"] = hit.float().mean().item()
        teacher_scores = 100.0 * (distractors == codes).T.float()
        teacher_values = teacher_scores.softmax(-1).unsqueeze(-1) * v[0].transpose(0, 1)
        teacher_hit = teacher_values.sum(1).argmax(-1) == 0
        metrics[f"teacher_recall_{distance}_hit_at_1"] = teacher_hit.float().mean().item()
    return metrics


def require_gqa_acceptance(recall_metrics, min_recall=0.9):
    """Require finite metrics and the configured hit rate at every probed distance."""
    failures = {
        name: value
        for name, value in recall_metrics.items()
        if not math.isfinite(value) or (name.startswith("recall_") and value < min_recall)
    }
    if not 0.0 <= min_recall <= 1.0:
        raise ValueError("minimum GQA recall must be in [0, 1]")
    if not any(name.startswith("recall_") for name in recall_metrics):
        raise ValueError("GQA acceptance requires student recall metrics")
    failures.update(
        (name, value)
        for name, value in recall_metrics.items()
        if name.startswith("flash_reference_") and value > 1e-3
    )
    if failures:
        raise ValueError(f"GQA acceptance failed (minimum recall {min_recall:g}): {failures}")


class GQA2RWKVSurgeon(TmixSurgeon[nn.Module, GQAScaffoldTimeMix]):
    def __init__(
        self, *, decay_scale=math.exp(-0.5), target_config=None, layer_idx=None, min_recall=None,
        dynamic_init=True,
    ):
        self.decay_scale = decay_scale
        self.target_config = target_config
        self.layer_idx = layer_idx
        self.min_recall = min_recall
        self.dynamic_init = dynamic_init

    def _accept_recall(self, target):
        use_flash = target.w0.is_cuda and target.w0.dtype == torch.bfloat16
        metrics = evaluate_gqa_recall(target, use_flash=use_flash)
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
        target = GaugeRwkvAttention(cfg, idx).to(source.q_proj.weight)
        return ArchitectureSpec(type(source), target, source.config, cfg)

    @torch.no_grad()
    def step1_math_init(self, source, spec, calibration=None):
        target = spec.target
        scaffold = GQAScaffoldTimeMix(source, target)
        assigned = initialize_controls(target)
        hidden = default_calibration(source, calibration, target.hidden_size)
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
        steps=1,
        config: DistillConfig | None = None,
        val_iter=None,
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
        )

    @torch.no_grad()
    def step3_absorb_error(self, state, source, calibration=None, *, v_first=None, batch_size=2):
        target = state.module.canonical
        if calibration is not None:

            def teacher_features(hidden):
                return _exact_features(source, hidden, state.module.rotary)

            def teacher(hidden):
                return source.o_proj(teacher_features(hidden).to(source.o_proj.weight))

            widened = state.module.banks > 1
            split = calibration_fit_split(calibration, target.tmix_hidden_size) if widened else None

            def output_nmse():
                outputs, expected = [], []
                for start in range(split, len(calibration), batch_size):
                    part = slice(start, start + batch_size)
                    first = None if v_first is None else v_first[part]
                    outputs.append(rwkv_forward(target, calibration[part], first)[0])
                    expected.append(teacher(calibration[part]))
                return nmse(torch.cat(outputs), torch.cat(expected))

            if split is not None:
                readout = (target.g_norm.weight, target.g_norm.bias, target.r_k, target.g2)
                original = [parameter.clone() for parameter in readout]
                initial_nmse = output_nmse()
            metrics = _absorb_gqa_readout(
                target, calibration, teacher_features, v_first, batch_size, self.min_recall
            )
            if split is not None:
                fitted_nmse = output_nmse() if metrics else initial_nmse
                keep_readout = fitted_nmse < initial_nmse
                if not keep_readout:
                    for parameter, value in zip(readout, original, strict=True):
                        parameter.copy_(value)
                baseline = fitted_nmse if keep_readout else initial_nmse
                original_projection = target.o_proj.weight.clone()
                metrics.update(
                    projected_nmse_before=initial_nmse,
                    projected_nmse_readout_candidate=fitted_nmse,
                    projected_readout_adopted=keep_readout,
                )

            # Several banks can expose almost identical features to the output projection.
            # Increase the ridge for that geometry and score the actual BF16/FP32 output.
            absorb_output_residual(
                target,
                calibration[:split],
                teacher,
                v_first=None if v_first is None else v_first[:split],
                batch_size=batch_size,
                ridge_factor=1e-4 if widened else 1e-6,
            )
            if split is not None:
                projection_nmse = output_nmse()
                keep_projection = projection_nmse < baseline
                if not keep_projection:
                    target.o_proj.weight.copy_(original_projection)
                metrics.update(
                    projected_nmse_output_candidate=projection_nmse,
                    projected_output_adopted=keep_projection,
                    projected_nmse_after=projection_nmse if keep_projection else baseline,
                )
            if metrics:
                state.reports.append(ErrorReport("absorb_readout", metrics))
        return SurgeryState(target, state.assigned_keys, "absorb_error", state.reports)

    def step4_blockwise_distill(self, state, source_block, target_block=None, cache=None, **kwargs):
        accept = self._accept_recall if self.min_recall is not None else None
        return super().step4_blockwise_distill(
            state, source_block, target_block, cache, accept=accept, **kwargs
        )

    @torch.no_grad()
    def step5_collect_metrics(self, source, candidate, calibration=None, **kwargs):
        hidden = default_calibration(source, calibration, source.q_proj.in_features)
        rotary = _rotary_embedding(source)
        if rotary is not None:
            rotary.to(hidden.device)
        if candidate is not None:
            actual, teacher = zip(*(
                (rwkv_forward(candidate, batch)[0], exact_gqa_attention(
                    source, batch, rotary=rotary,
                )) for batch in hidden.split(2)
            ), strict=True)
            report = ErrorReport.from_tensors(
                "final", torch.cat(actual), torch.cat(teacher), prefix="tmix_"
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
