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
from transformers.models.rwkv.modeling_rwkv import RwkvAttention, load_flash_rwkv2

from ..utils.math_ops import default_calibration, fit_channel_affine, geometric_mean, least_squares
from ..utils.metrics import ErrorReport, nmse
from ..utils.protocols import ArchitectureSpec, DistillConfig, SurgeryState
from .base import (
    TmixSurgeon,
    absorb_output_residual,
    dplr_forward,
    dplr_scan,
    initialize_controls,
    prepare_wkv,
    rwkv_forward,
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


def _project_output(source, heads, gate):
    features = heads.transpose(1, 2).flatten(-2)
    if gate is not None:
        features = features * gate
    return source.o_proj(features.to(source.o_proj.weight))


def exact_gqa_attention(source, hidden, *, rotary=None, position_ids=None):
    """Source softmax with repeated K/V heads, optional RMSNorm, RoPE and sigma gate."""
    if rotary is None:
        rotary = _rotary_embedding(source)
        if rotary is not None:
            rotary.to(hidden.device)
    *_, query, key, value, gate = _parts(source, hidden, rotary, position_ids)
    return _project_output(source, _exact(query, key, value, scaling=source.scaling), gate)


def _feature(tensor, width):
    projected = tensor[..., : width // 2]
    scale = projected.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
    return torch.cat((projected.relu(), (-projected).relu()), -1) / scale + 1e-4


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
        halves = self.source.head_dim // width

        def repeat(features):
            return features.transpose(1, 2).repeat_interleave(halves, dim=2)

        def split(features):
            return features.reshape(*hidden.shape[:2], target.num_heads, width).float()

        feature = self.lambda_feature
        q_features, k_features = _feature(q, width), _feature(key, width)
        read = repeat(q_features).lerp(
            split(r) + repeat(_linear_features(q - q_static, self.q_map)), feature
        )
        write = repeat(k_features).lerp(
            split(k) + repeat(_linear_features(key - k_static, self.k_map)), feature
        )
        value = split(source_value.transpose(1, 2)).lerp(split(v), feature)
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
            # With identity transitions, the causal matrix product contracts the same state.
            numerator, mass = _linear_attention(q_features, k_features, source_value)
            raw = split(numerator.transpose(1, 2))
            denominator = repeat(mass)
        else:
            raw = scan(value)
            if self.lambda_denominator != 1:
                denominator = scan(torch.ones_like(value))[..., :1]
        if feature != 1:
            # The exact softmax kernel has a residual outside the finite feature span.
            # Fade that residual in the numerator while interpolating the writes and reads above.
            unsplit_value = value.flatten(-2).unflatten(-1, (-1, self.source.head_dim))
            unsplit_value = unsplit_value.transpose(1, 2)
            feature_raw, feature_mass = _linear_attention(q_features, k_features, unsplit_value)
            exact = _exact(q, key, unsplit_value, scaling=self.source.scaling)
            raw = raw + split(
                ((exact * feature_mass - feature_raw) * (1 - feature)).transpose(1, 2)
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
        if source_gate is None:
            source_gate = torch.ones_like(gate)
        gate = source_gate.float().lerp(gate.float(), feature)
        features = normalized.flatten(-2) * gate
        if max(values) < 1:
            weight = self.source.o_proj.weight.lerp(target.o_proj.weight, max(values))
            return F.linear(features.to(weight), weight), first
        return target.o_proj(features.to(target.o_proj.weight)), first


def _fit_gqa(source, target, hidden, scaffold):
    q_heads, kv_heads, width = _geometry(source)
    repeats = q_heads // kv_heads
    halves = width // target.head_size
    q, k, _, _, qr, kr, v, _ = _parts(source, hidden, scaffold.rotary)
    size = target.head_size
    q_feat, k_feat = _feature(qr, size), _feature(kr, size)
    q_map, k_map = _fit_features(qr, q_feat), _fit_features(kr, k_feat)
    scaffold.q_map, scaffold.k_map = q_map, k_map
    _, mass = _linear_attention(q_feat, k_feat, v)
    scaffold.denominator_gauge = geometric_mean(mass.squeeze(-1), (0, 2)).repeat_interleave(halves)
    q_weight = source.q_proj.weight.float().reshape(q_heads, -1, hidden.shape[-1])
    k_weight = (
        source.k_proj.weight.float().reshape(kv_heads, width, -1).repeat_interleave(repeats, 0)
    )
    v_weight = source.v_proj.weight.reshape(kv_heads, width, -1)
    v_weight = v_weight.repeat_interleave(repeats, 0)
    for name, raw, mapping, weight in (
        ("q", q, q_map, q_weight[:, :width]),
        ("k", k, k_map, k_weight),
    ):
        if hasattr(source, f"{name}_norm"):
            rms = (raw.square().mean(-1) + getattr(source, f"{name}_norm").eps).sqrt()
            norm_gauge = geometric_mean(rms, (0, 2))
            setattr(scaffold, f"{name}_rms", norm_gauge)
            gauge = _gamma(source, f"{name}_norm")[None, :] / norm_gauge[:, None]
            weight = weight * gauge.unsqueeze(-1)
        rows = (mapping.transpose(1, 2) @ weight).repeat_interleave(halves, 0)
        projection = target.r_proj if name == "q" else target.k_proj
        projection.weight.copy_(rows.flatten(0, 1))
    target.v_proj.weight.copy_(v_weight.flatten(0, 1))
    target.o_proj.weight.copy_(source.o_proj.weight)
    if _gated(source):
        target.g1.copy_(q_weight[:, width:].reshape(target.tmix_hidden_size, -1).T)
        target.g2.copy_(
            torch.eye(target.tmix_hidden_size, device=hidden.device, dtype=target.g2.dtype)
        )

    q_canonical = (
        target.r_proj(hidden).unflatten(-1, (target.num_heads, size)).transpose(1, 2).float()
    )
    k_canonical = (
        target.k_proj(hidden).unflatten(-1, (target.num_heads, size)).transpose(1, 2).float()
    )
    v_split = (
        v.transpose(1, 2)
        .reshape(hidden.shape[0], hidden.shape[1], target.num_heads, size)
        .transpose(1, 2)
    )
    numerator, _ = _linear_attention(q_canonical, k_canonical, v_split)
    normalized = _normalized_heads(numerator, target)
    teacher = _exact(qr, kr, v, scaling=source.scaling)
    weight, bias, error = fit_channel_affine(
        normalized.transpose(1, 2).flatten(-2), teacher.transpose(1, 2).flatten(-2)
    )
    target.g_norm.weight.copy_(weight)
    target.g_norm.bias.copy_(bias)
    return {
        "E3_linear_q_nmse": nmse(_linear_features(qr, q_map), q_feat),
        "E3_linear_k_nmse": nmse(_linear_features(kr, k_map), k_feat),
        "E4_affine_nmse": error,
    }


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
        shortcut = (q[:, -1] * k[:, -1] * attn.r_k.float()).sum(-1, keepdim=True) * v[:, -1]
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
    def __init__(self, *, decay_scale=math.exp(-0.5), target_config=None, layer_idx=None):
        self.decay_scale = decay_scale
        self.target_config = target_config
        self.layer_idx = layer_idx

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
            head_size=128,
            decay_scale=self.decay_scale,
            gate_low_rank_dim=heads * width,
        )
        idx = source.layer_idx if self.layer_idx is None else self.layer_idx
        target = RwkvAttention(cfg, idx).to(source.q_proj.weight)
        return ArchitectureSpec(type(source), target, source.config, cfg)

    @torch.no_grad()
    def step1_math_init(self, source, spec, calibration=None):
        target = spec.target
        scaffold = GQAScaffoldTimeMix(source, target)
        assigned = initialize_controls(target)
        hidden = default_calibration(source, calibration, target.hidden_size)
        metrics = _fit_gqa(source, target, hidden, scaffold)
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
        )

    @torch.no_grad()
    def step3_absorb_error(self, state, source, calibration=None, **kwargs):
        target = state.module.canonical
        if calibration is not None:
            teacher = exact_gqa_attention(source, calibration, rotary=state.module.rotary)
            absorb_output_residual(target, calibration, teacher)
        return SurgeryState(target, state.assigned_keys, "absorb_error", state.reports)

    @torch.no_grad()
    def step5_collect_metrics(self, source, candidate, calibration=None, **kwargs):
        hidden = default_calibration(source, calibration, source.q_proj.in_features)
        rotary = _rotary_embedding(source)
        if rotary is not None:
            rotary.to(hidden.device)
        q, k, qn, kn, qr, kr, v, gate = _parts(source, hidden, rotary)
        teacher = _project_output(source, _exact(qr, kr, v, scaling=source.scaling), gate)
        if candidate is not None:
            report = ErrorReport.from_tensors(
                "final", rwkv_forward(candidate, hidden)[0], teacher, prefix="tmix_"
            )
            if kwargs.get("recall_distances"):
                report.metrics.update(evaluate_gqa_recall(candidate, kwargs["recall_distances"]))
            return report
        state = self.step1_math_init(source, self.step0_load_architecture(source), hidden)
        attn = state.module.canonical
        decay = math.exp(
            -attn.config.decay_scale * torch.sigmoid(attn.w0.float().flatten()[0]).item()
        )
        numerator, denominator = _linear_attention(
            _feature(qr, attn.head_size), _feature(kr, attn.head_size), v
        )
        replacement = _normalized_heads(numerator, attn, affine=True)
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
        q_fit = _fit_features(qr, _feature(qr, attn.head_size))
        k_fit = _fit_features(kr, _feature(kr, attn.head_size))
        linear_num, linear_den = _linear_attention(
            _linear_features(qr, q_fit), _linear_features(kr, k_fit), v
        )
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
            "E3_linearize_features": nmse(
                _project_output(source, linear_num / linear_den, gate), teacher
            ),
            "E4_remove_denominator": nmse(_project_output(source, replacement, gate), teacher),
            "E5_decay": nmse(
                _project_output(
                    source, _exact(qr, kr, v, scaling=source.scaling, retention=decay), gate
                ),
                teacher,
            ),
        }
        metrics.update(state.reports[0].metrics)
        return ErrorReport("audit", metrics)
