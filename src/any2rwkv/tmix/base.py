"""Shared surgery operations on the canonical RWKV-7 TimeMix."""

from dataclasses import asdict

import torch
import torch.nn.functional as F
from transformers.models.rwkv.modeling_rwkv import RwkvAttention, load_flash_rwkv2

from ..utils.math_ops import (
    least_squares,
    solve_normal_equations,
    streaming_channel_affine,
    streaming_least_squares,
    streaming_normal_equations,
)
from ..utils.metrics import ErrorReport
from ..utils.protocols import BlockSurgeon, DistillConfig, TIntermediate, TSource, fit_outputs


class GaugeRwkvAttention(RwkvAttention):
    """RWKV-7 TimeMix with a persistent per-head receptance scale."""

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.register_buffer("r_scale", torch.ones(self.num_heads, 1))

    def _prepare_wkv(self, xr, xw, xk, xv, xa, xg, v_first):
        dtype = xr.dtype
        r = self.r_proj(xr.to(self.r_proj.weight.dtype))
        k = self.k_proj(xk.to(self.k_proj.weight.dtype)).float()
        v = self.v_proj(xv.to(self.v_proj.weight.dtype))
        decay = (xw.to(self.w1.dtype) @ self.w1).tanh() @ self.w2
        rate = self.a0.flatten().float() + (xa.to(self.a1.dtype) @ self.a1 @ self.a2).float()
        rate = rate.sigmoid().to(self.a0.dtype).float()
        gate = (xg.to(self.g1.dtype) @ self.g1).sigmoid() @ self.g2
        if self.layer_idx == 0 or v_first is None:
            v_first = v
        else:
            value_projection = xv.to(self.v1.dtype) @ self.v1 @ self.v2
            value_gate = self.v0.flatten().float() + value_projection.float()
            v = v.float() + (v_first.float() - v.float()) * value_gate.sigmoid()
        direction = F.normalize(
            (k * self.k_k.flatten().float()).unflatten(-1, (self.num_heads, self.head_size)),
            dim=-1,
        ).flatten(-2)
        k = k * (1.0 + (rate - 1.0) * self.k_a.flatten().float())
        tensors = (r, decay, k, v, -direction, direction * rate, gate, v_first)
        return tuple(t.to(dtype) for t in tensors)

    def _flash_shifts(self, hidden_states, attention_shift=None, cu_seqlens=None):
        dtype = hidden_states.dtype
        if self.x_w.dtype == torch.float32 and cu_seqlens is None:
            shifted = _shift_inputs(self, hidden_states, attention_shift)
            return shifted if attention_shift is None else (*shifted, hidden_states[:, -1])
        shifts = load_flash_rwkv2().pretrain_tmix_tokenshift_bf16(
            hidden_states.contiguous().squeeze(0) if cu_seqlens is not None
            else hidden_states.contiguous(),
            *(getattr(self, f"x_{name}").flatten().to(dtype) for name in "rwkvag"),
            initial_shift=attention_shift.contiguous() if attention_shift is not None else None,
            cu_seqlens=cu_seqlens,
            return_final_state=attention_shift is not None,
        )
        if cu_seqlens is not None:
            shifts = tuple(shift.unsqueeze(0) for shift in shifts)
        return shifts

    def _training_forward(
        self, hidden_states, v_first, attention_shift, wkv_state,
        use_unfused_projections, cu_seqlens,
    ):
        backend = load_flash_rwkv2()
        dtype = hidden_states.dtype
        shifts = self._flash_shifts(hidden_states, attention_shift, cu_seqlens)
        r, decay, k, v, left, right, gate, first = self._prepare_wkv(*shifts[:6], v_first)
        inputs = (r, decay, k, v, left, right)
        if cu_seqlens is not None:
            inputs = tuple(t.view(-1, self.num_heads, self.head_size) for t in inputs)
        raw = backend.pretrain_tmix_wkv7_recurrent_bf16(
            *inputs, head_size=self.head_size, initial_state=wkv_state, cu_seqlens=cu_seqlens,
            return_final_state=wkv_state is not None, decay_bias=self.w0.flatten(),
            decay_scale=self.config.decay_scale,
        )
        next_state = None
        if wkv_state is not None:
            raw, next_state = raw
        if self.g_norm.weight.dtype == torch.float32 or self.r_k.dtype == torch.float32:
            output, _ = readout(self, raw, r, k, v, gate)
        else:
            raw = _unscale_raw(self, raw).reshape_as(r)
            output = backend.pretrain_tmix_readout_bf16(
                raw.to(dtype).contiguous(), r, k, v, self.r_k.to(dtype),
                self.g_norm.weight.to(dtype), self.g_norm.bias.to(dtype), gate,
                head_size=self.head_size,
            )
            output = self.o_proj(output.to(self.o_proj.weight.dtype))
        next_shift = shifts[6] if attention_shift is not None else None
        return output.to(dtype), first, next_shift, next_state


@torch.no_grad()
def rebalance_rwkv_gauge(attn: GaugeRwkvAttention, target_rms=0.02):
    """Condition each receptance head while preserving GroupNorm and the RKV shortcut."""
    weights = attn.r_proj.weight.unflatten(0, (attn.num_heads, attn.head_size))
    rms = weights.float().square().mean((1, 2)).sqrt().unsqueeze(-1)
    scale = torch.where(rms > 0, target_rms / rms, 1.0)
    if weights.dtype in (torch.bfloat16, torch.float16):
        # Powers of two preserve the input weights and the fused kernel's rounding.
        scale = scale.log2().round().exp2()
    weights.mul_(scale.unsqueeze(-1))
    attn.r_k.div_(scale)
    attn.r_scale.mul_(scale)


def _unscale_raw(attn, raw):
    # GN(c*x, eps*c**2) == GN(x, eps). Undo c before the fixed-epsilon kernel.
    if not isinstance(attn, GaugeRwkvAttention):
        return raw
    return (raw.reshape(-1, attn.num_heads, attn.head_size) / attn.r_scale).reshape_as(raw)


class TmixSurgeon(BlockSurgeon[TSource, RwkvAttention, TIntermediate]):
    def _distill_scaffold(
        self,
        state,
        teacher,
        batch_iter,
        *,
        steps,
        config: DistillConfig | None,
        val_iter,
        lambdas,
        accept=None,
        sharded=False,
    ):
        scaffold = state.module
        scaffold.set_lambdas(1.0, **lambdas)
        controls = {name: getattr(scaffold, name) for name in scaffold.lambda_names}
        if batch_iter is None or not any(controls.values()):
            return state

        @torch.no_grad()
        def pairs(batches):
            batches = (batches,) if isinstance(batches, torch.Tensor) else batches
            return [(hidden, teacher(hidden)) for hidden in batches if len(hidden)]

        summary = fit_outputs(
            scaffold.canonical,
            pairs(batch_iter),
            lambda hidden: scaffold(hidden)[0],
            steps=1 if steps is None and config is None else steps,
            config=config,
            val_pairs=None if val_iter is None else pairs(val_iter),
            accept=accept,
            sharded=sharded,
        )
        state.reports.append(ErrorReport("intra_distill", asdict(summary) | controls))
        return state

    def step4_blockwise_distill(self, state, source_block, target_block=None, cache=None, **kwargs):
        return distill_block(state, target_block, cache, **kwargs)


def dplr_scan(r, k, v, left, right, log_decay, state=None):
    """DPLR recurrence, with the state indexed by key then value."""
    batch, _, heads, width = r.shape
    if state is None:
        state = r.new_zeros(batch, heads, width, v.shape[-1], dtype=torch.float32)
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


def dplr_forward(r, k, v, left, right, log_decay, *, flash=False, decay_scale=8.0):
    if not flash:
        return dplr_scan(r, k, v, left, right, log_decay)[0]
    logits = (-log_decay / decay_scale).clamp(1e-8, 1 - 1e-6).logit().expand_as(r)
    result = load_flash_rwkv2().pretrain_tmix_wkv7_recurrent_bf16(
        *(
            value.flatten(-2).to(torch.bfloat16).contiguous()
            for value in (r, logits, k, v, left, right)
        ),
        head_size=r.shape[-1],
        decay_scale=decay_scale,
    )
    return result.reshape_as(v).float()


def _shift_inputs(attn, hidden, shift):
    previous = (
        F.pad(hidden[:, :-1], (0, 0, 1, 0))
        if shift is None
        else torch.cat((shift[:, None], hidden[:, :-1]), dim=1)
    )
    if isinstance(attn, GaugeRwkvAttention) and attn.x_w.dtype == torch.float32:
        delta = previous.float() - hidden.float()
        return tuple(
            (hidden + delta * getattr(attn, f"x_{name}")).to(hidden.dtype)
            if name in "rkg" else hidden + delta * getattr(attn, f"x_{name}")
            for name in "rwkvag"
        )
    delta = previous - hidden
    return tuple(hidden + delta * getattr(attn, f"x_{name}") for name in "rwkvag")


def prepare_wkv(attn, hidden, first, shift=None):
    shifted = _shift_inputs(attn, hidden, shift)
    if attn.layer_idx and first is None and not isinstance(attn, GaugeRwkvAttention):
        first = attn.v_proj(shifted[3].to(attn.v_proj.weight.dtype))
    return attn._prepare_wkv(*shifted, first)


def readout(attn, raw, r, k, v, gate):
    shape = (attn.num_heads, attn.head_size)
    raw = _unscale_raw(attn, raw)
    raw = raw.reshape(-1, attn.tmix_hidden_size)
    norm = attn.g_norm
    if norm.weight.dtype == torch.float32 or attn.r_k.dtype == torch.float32:
        normalized = F.group_norm(raw.float(), norm.num_groups, norm.weight.float(),
                                  norm.bias.float(), norm.eps)
    else:
        normalized = norm(raw.to(norm.weight.dtype))
    shortcut = (r.float() * k.float()).unflatten(-1, shape) * attn.r_k.float()
    shortcut = shortcut.sum(-1, keepdim=True) * v.float().unflatten(-1, shape)
    boundary = normalized.reshape_as(r).float() + shortcut.flatten(-2)
    features = boundary * gate.float()
    return attn.o_proj(features.to(attn.o_proj.weight)), features


def _reference_features(attn, hidden, v_first=None, shift=None, state=None):
    r, decay, k, v, left, right, gate, first = prepare_wkv(attn, hidden, v_first, shift)
    log_decay = -attn.config.decay_scale * (decay.float() + attn.w0.flatten().float()).sigmoid()
    shape = (attn.num_heads, attn.head_size)
    raw, next_state = dplr_scan(
        *(value.unflatten(-1, shape) for value in (r, k, v, left, right, log_decay)),
        None if state is None else state.transpose(-1, -2),
    )
    return raw, (r, k, v, gate), first, next_state


def wkv_features(attn: RwkvAttention, hidden, v_first=None):
    r, decay, k, v, left, right, gate, _ = prepare_wkv(attn, hidden, v_first)
    if hidden.is_cuda and hidden.dtype == torch.bfloat16:
        raw = load_flash_rwkv2().pretrain_tmix_wkv7_recurrent_bf16(
            *(tensor.contiguous() for tensor in (r, decay, k, v, left, right)),
            head_size=attn.head_size,
            decay_scale=attn.config.decay_scale,
            decay_bias=attn.w0.flatten(),
        )
    else:
        log_decay = -attn.config.decay_scale * (decay.float() + attn.w0.flatten().float()).sigmoid()
        raw, _ = dplr_scan(
            *(
                tensor.unflatten(-1, (attn.num_heads, attn.head_size))
                for tensor in (r, k, v, left, right, log_decay)
            )
        )
    return raw, (r, k, v, gate)


def rwkv_reference(attn: RwkvAttention, hidden, v_first=None, shift=None, state=None):
    """PyTorch reference for the pinned RwkvAttention, including its cache layout."""
    raw, inputs, first, next_state = _reference_features(attn, hidden, v_first, shift, state)
    output, _ = readout(attn, raw, *inputs)
    return output, first, hidden[:, -1], next_state.transpose(-1, -2).contiguous()


def rwkv_forward(attn: RwkvAttention, hidden, v_first=None, *, cache=None):
    """Dispatch to the pinned FlashRWKV2 path or the PyTorch reference."""
    flash = hidden.is_cuda and hidden.dtype == torch.bfloat16
    shift = state = None
    if cache is not None:
        shift, state, _ = cache.layer_states(
            attn.layer_idx,
            hidden,
            training=torch.is_grad_enabled(),
            materialize=not flash or torch.is_grad_enabled(),
        )
    if flash and cache is not None and not torch.is_grad_enabled():
        r, decay, k, v, left, right, gate, first = prepare_wkv(attn, hidden, v_first, shift)
        backend = load_flash_rwkv2()
        shape = (-1, attn.num_heads, attn.head_size)
        raw = cache.recurrent_forward(
            backend,
            *(value.reshape(shape).contiguous() for value in (r, decay, k, v, left, right)),
            state,
            attn.w0.flatten(),
            cache.recurrent_metadata(backend, *hidden.shape[:2], hidden.device),
        )
        output, _ = readout(attn, raw, r, k, v, gate)
        cache.update_layer(attn.layer_idx, attention_shift=hidden[:, -1], training=False)
        return output, first
    if flash:
        if attn.layer_idx and v_first is None and not isinstance(attn, GaugeRwkvAttention):
            xv = _shift_inputs(attn, hidden, shift)[3]
            v_first = attn.v_proj(xv.to(attn.v_proj.weight.dtype))
        result = attn(hidden, v_first, shift, state, use_unfused_projections=True)
    else:
        result = rwkv_reference(attn, hidden, v_first, shift, state)
    output, first, next_shift, next_state = result
    if cache is not None:
        cache.update_layer(attn.layer_idx, next_shift, next_state, training=torch.is_grad_enabled())
    return output, first


def initialize_controls(target: RwkvAttention):
    """Set a neutral recurrence and a constant unit gate before assigning projections."""
    assigned = set()
    with torch.no_grad():
        if isinstance(target, GaugeRwkvAttention):
            torch.nn.init.ones_(target.r_scale)
            assigned.add("r_scale")
        for name, parameter in target.named_parameters():
            if name in {"r_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight"}:
                continue
            torch.nn.init.constant_(
                parameter,
                {
                    "w0": -12,
                    "a0": -12,
                    "v0": -16,
                    "k_k": 1,
                    "g_norm.weight": 1,
                }.get(name, 0)
            )
            assigned.add(name)
        if target.layer_idx > 0 and hasattr(target, "v1") and hasattr(target, "v2"):
            # Keep v2 zero so the value residual starts unchanged and can learn on step one.
            generator = torch.Generator(device="cpu").manual_seed(0)
            target.v1.copy_(
                torch.randn(target.v1.shape, generator=generator, device="cpu", dtype=torch.float32)
                * 0.01
            )
        if not getattr(target.g2, "_is_hf_initialized", False):
            target.g2[0].fill_(2)
    return assigned


@torch.no_grad()
def absorb_output_residual(
    target: RwkvAttention,
    hidden,
    teacher,
    *,
    v_first=None,
    batch_size=2,
    norm_target=None,
    fit_norm=False,
    ridge_factor=1e-6,
    validation_split=None,
    active_width=None,
    reference_hidden=None,
):
    """Fit the output residual using batch-local features and accumulated normal equations."""

    fit_stop = len(hidden) if validation_split is None else validation_split

    def batches(begin=0, stop=len(hidden)):
        for start in range(begin, stop, batch_size):
            part = slice(start, min(start + batch_size, stop))
            first = None if v_first is None else v_first[part]
            prefixes = [(hidden[part], first, 1.0)]
            if reference_hidden is not None:
                # The teacher prefix is the reference for both local and propagated metrics.
                prefixes.insert(0, (reference_hidden[part], None, 2.0))
            for inputs, first, weight in prefixes:
                raw, features = wkv_features(target, inputs, first)
                expected = teacher(inputs) if callable(teacher) else teacher[part]
                if fit_norm:
                    expected, desired_norm = expected
                else:
                    desired_norm = None if norm_target is None else norm_target[part]
                yield raw, features, expected, desired_norm, weight

    if fit_norm or norm_target is not None:

        def channel_batches():
            for raw, _, _, desired, _ in batches(stop=fit_stop):
                flat = _unscale_raw(target, raw.float()).reshape(-1, target.tmix_hidden_size)
                group = F.group_norm(flat, target.num_heads, eps=target.g_norm.eps)
                yield group, desired, None

        weight, bias = streaming_channel_affine(channel_batches())
        if (
            torch.isfinite(weight.to(target.g_norm.weight)).all()
            and torch.isfinite(bias.to(target.g_norm.bias)).all()
        ):
            target.g_norm.weight.copy_(weight)
            target.g_norm.bias.copy_(bias)

    def residual_batches(begin=0, stop=fit_stop, *, validation=None):
        for raw, inputs, expected, _, weight in batches(begin, stop):
            prediction, features = readout(target, raw, *inputs)
            design = features.flatten(0, 1).to(target.o_proj.weight.dtype)
            expected = expected.flatten(0, 1).float()
            residual = expected - prediction.flatten(0, 1).float()
            if validation is not None:
                validation.append((design, expected, expected.new_full((len(expected), 1), weight)))
            if weight != 1:
                design, residual = design.float() * weight**0.5, residual * weight**0.5
            yield design, residual

    if validation_split is not None:
        projection = target.o_proj.weight
        gram_tr, cross_tr = streaming_normal_equations(residual_batches())
        validation = []
        gram_va, cross_va = streaming_normal_equations(
            residual_batches(fit_stop, len(hidden), validation=validation)
        )
        design, expected, weights = (torch.cat(parts) for parts in zip(*validation, strict=True))
        ch_rms = (
            (expected.square() * weights).sum(0, keepdim=True)
            .div(weights.sum().clamp_min(1e-12)).sqrt().clamp_min(1e-4)
        )
        norm_expected = expected / ch_rms
        energy = (norm_expected.square() * weights).sum().clamp_min(1e-12)

        def score(weight):
            prediction = F.linear(design, weight).float() / ch_rms
            return (((prediction - norm_expected).square() * weights).sum() / energy).item()

        baseline = best_error = score(projection)
        best_weight = best_ridge = best_width = None
        full_width = gram_tr.shape[-1]
        widths = (full_width,) if active_width is None else (active_width, full_width)
        for width in widths:
            # The restricted solve can retain the narrow model's fitted projection.
            for ridge in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
                correction = solve_normal_equations(
                    gram_tr[:width, :width], cross_tr[:width], ridge_factor=ridge
                )
                weight = projection.clone()
                weight[:, :width].copy_(projection[:, :width].float() + correction)
                error = score(weight)
                if error < best_error:
                    best_weight, best_error, best_ridge = weight, error, ridge
                    best_width = width
        if best_weight is not None:
            width = best_width
            correction = solve_normal_equations(
                gram_tr[:width, :width] + gram_va[:width, :width],
                cross_tr[:width] + cross_va[:width],
                ridge_factor=best_ridge,
            )
            refit = (projection[:, :width].float() + correction).to(projection)
            if torch.isfinite(refit).all():
                projection[:, :width].copy_(refit)
            else:
                projection.copy_(best_weight)
        # Report the validation scores used for selection before the full-calibration refit.
        return {
            "projected_nmse_before_output": baseline,
            "projected_nmse_after": best_error,
            "projected_output_adopted": best_weight is not None,
            "projected_output_ridge_factor": best_ridge,
            "projected_output_input_width": best_width,
        }

    if (
        hidden.shape[0] <= batch_size
        and hidden.shape[0] * hidden.shape[1] < target.tmix_hidden_size
    ):
        correction = least_squares(*next(residual_batches()), ridge_factor=ridge_factor)
    else:
        correction = streaming_least_squares(residual_batches(), ridge_factor=ridge_factor)
    weight = target.o_proj.weight.float() + correction
    if torch.isfinite(weight.to(target.o_proj.weight)).all():
        target.o_proj.weight.copy_(weight)


def distill_block(
    state, target_block, cache, *, forward=None, steps=None, config=None, accept=None, loss_fn=None,
    sharded=False,
):
    if forward is not None and (steps or config is not None):
        hidden, first = (cache.load(), cache.load_v_first()) if cache is not None else (None, None)
        pairs, predict, *validation = forward(state.module, hidden, first)
        summary = fit_outputs(
            state.module,
            pairs,
            predict,
            steps=steps,
            config=config,
            val_pairs=validation[0] if validation else None,
            accept=accept,
            loss_fn=loss_fn,
            sharded=sharded,
        )
        metrics = asdict(summary)
        if loss_fn is not None:
            metrics["train_loss"] = metrics.pop("train_nmse")
            metrics["val_loss"] = metrics.pop("val_nmse")
        state.reports.append(ErrorReport("block_distill", metrics))
    return state
