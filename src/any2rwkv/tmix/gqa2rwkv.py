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

from ..utils.metrics import ErrorReport, nmse
from ..utils.protocols import ArchitectureSpec, BlockSurgeon, SurgeryState, fit_outputs
from .gdn2rwkv import (
    _calibration,
    _prepare,
    _scan,
    absorb_output,
    attention_forward,
    distill_block,
    fit_channel_affine,
    geometric_mean,
    initialize_controls,
    least_squares,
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
        self.set_lambdas(0.0)

    def set_lambdas(self, value=1.0, **overrides):
        for name in self.lambda_names:
            setattr(self, name, overrides.get(name, value))

    def forward(self, hidden, v_first=None, position_ids=None):
        target = self.canonical
        if all(getattr(self, name) == 1 for name in self.lambda_names):
            return attention_forward(target, hidden, v_first)
        q, k, qn, kn, qr, kr, value, gate = _parts(self.source, hidden, self.rotary, position_ids)
        # Separate ablations for position rotation, dynamic norm and feature linearization.
        q = qr.lerp(qn, self.lambda_rope).lerp(
            q * _gamma(self.source, "q_norm"), self.lambda_qk_norm
        )
        k = kr.lerp(kn, self.lambda_rope).lerp(
            k * _gamma(self.source, "k_norm"), self.lambda_qk_norm
        )
        heads = _exact(q, k, value, scaling=self.source.scaling)
        numerator, denominator = _linear_attention(
            _feature(q, target.head_size),
            _feature(k, target.head_size),
            value,
        )
        linear = numerator / denominator.clamp_min(1e-12)
        normalized = _normalized_heads(numerator, target, affine=True)
        hybrid = _project_output(
            self.source,
            heads.lerp(linear, self.lambda_feature).lerp(normalized, self.lambda_denominator),
            gate,
        )
        if not any(getattr(self, name) for name in self.lambda_names):
            return hybrid, target.v_proj(hidden) if v_first is None else v_first
        canonical, first = attention_forward(target, hidden, v_first)
        blend = (self.lambda_feature + self.lambda_rope + self.lambda_qk_norm) / 3
        return hybrid.lerp(canonical, blend), first


def _fit_gqa(source, target, hidden, rotary):
    q_heads, kv_heads, width = _geometry(source)
    repeats = q_heads // kv_heads
    halves = width // target.head_size
    q, k, _, _, qr, kr, v, _ = _parts(source, hidden, rotary)
    size = target.head_size
    q_feat, k_feat = _feature(qr, size), _feature(kr, size)
    q_map, k_map = _fit_features(qr, q_feat), _fit_features(kr, k_feat)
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
            gauge = _gamma(source, f"{name}_norm")[None, :] / geometric_mean(rms, (0, 2))[:, None]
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
def evaluate_gqa_recall(target, distances=(128, 256, 512, 1024), *, use_flash=False):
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
        _, logits, _, _, _, _, gate, _ = _prepare(attn, controls, None)
        rate = (attn.a0.flatten().float() + (controls @ attn.a1 @ attn.a2).float()).sigmoid()
        direction = F.normalize(k * attn.k_k.float().reshape(heads, width), dim=-1)
        rate = rate.reshape_as(k)
        k = k * (1 + (rate - 1) * attn.k_a.float().reshape(heads, width))
        logits = logits.float() + attn.w0.flatten().float()
        if use_flash:
            backend = load_flash_rwkv2()
            raw = (
                backend.pretrain_tmix_wkv7_recurrent_bf16(
                    *(
                        x.flatten(-2).to(torch.bfloat16).contiguous()
                        for x in (q, logits.reshape_as(k), k, v, -direction, direction * rate)
                    ),
                    head_size=width,
                    decay_scale=attn.config.decay_scale,
                )
                .reshape_as(v)
                .float()
            )
        else:
            decay = -attn.config.decay_scale * logits.sigmoid().reshape_as(k)
            raw = _scan(q, k, v, -direction, direction * rate, decay)[0]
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


class GQA2RWKVSurgeon(BlockSurgeon[nn.Module, RwkvAttention, GQAScaffoldTimeMix]):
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
        hidden = _calibration(source, calibration, target.hidden_size)
        metrics = _fit_gqa(source, target, hidden, scaffold.rotary)
        assigned.update(f"{name}_proj.weight" for name in "rkvo")
        return SurgeryState(scaffold, assigned, reports=[ErrorReport("math_init", metrics)])

    def step2_intra_block_distill(self, state, source, batch_iter=None, *, steps=1, **lambdas):
        scaffold = state.module
        scaffold.set_lambdas(1.0, **lambdas)
        if batch_iter is not None and any(
            getattr(scaffold, name) for name in scaffold.lambda_names
        ):
            batches = (batch_iter,) if isinstance(batch_iter, torch.Tensor) else batch_iter
            with torch.no_grad():
                pairs = [
                    (x, exact_gqa_attention(source, x, rotary=scaffold.rotary)) for x in batches
                ]
            fit_outputs(scaffold.canonical, pairs, lambda x: scaffold(x)[0], steps=steps)
        return state

    @torch.no_grad()
    def step3_absorb_error(self, state, source, calibration=None, **kwargs):
        target = state.module.canonical
        if calibration is not None:
            teacher = exact_gqa_attention(source, calibration, rotary=state.module.rotary)
            absorb_output(target, calibration, teacher)
        return SurgeryState(target, state.assigned_keys, "absorb_error", state.reports)

    def step4_blockwise_distill(self, state, source_block, target_block=None, cache=None, **kwargs):
        return distill_block(state, target_block, cache, **kwargs)

    @torch.no_grad()
    def step5_collect_metrics(self, source, candidate, calibration=None, **kwargs):
        hidden = _calibration(source, calibration, source.q_proj.in_features)
        rotary = _rotary_embedding(source)
        if rotary is not None:
            rotary.to(hidden.device)
        q, k, qn, kn, qr, kr, v, gate = _parts(source, hidden, rotary)
        teacher = _project_output(source, _exact(qr, kr, v, scaling=source.scaling), gate)
        if candidate is not None:
            report = ErrorReport.from_tensors(
                "final", attention_forward(candidate, hidden)[0], teacher, prefix="tmix_"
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
