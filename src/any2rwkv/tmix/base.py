"""Shared surgery operations on the canonical RWKV-7 TimeMix."""

from dataclasses import asdict
from heapq import heapify, heapreplace
from typing import NamedTuple

import tilelang
import tilelang.language as T
import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5RMSNorm,
    Qwen3_5TextRotaryEmbedding,
    apply_rotary_pos_emb,
    rotate_half,
)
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

    def _expand_key(self, key):
        return key

    def _expand_value(self, value):
        return value

    def _controls(self, w_lr, a_lr):
        decay = w_lr @ self.w2
        rate = self.a0.flatten().float() + (a_lr @ self.a2).float()
        return decay, rate.sigmoid().to(self.a0.dtype).float()

    def _project_wkv(self, xr, xw, xk, xv, xa, xg, v_first, *, mix_value=True):
        r = self.r_proj(xr.to(self.r_proj.weight.dtype))
        k = self.k_proj(xk.to(self.k_proj.weight.dtype))
        local_value = self.v_proj(xv.to(self.v_proj.weight.dtype))
        v = self._expand_value(local_value)
        w_lr = (xw.to(self.w1.dtype) @ self.w1).tanh()
        a_lr = xa.to(self.a1.dtype) @ self.a1
        gate = (xg.to(self.g1.dtype) @ self.g1).sigmoid() @ self.g2
        if self.layer_idx == 0 or v_first is None:
            v_first = v
        elif mix_value:
            value_projection = xv.to(self.v1.dtype) @ self.v1 @ self.v2
            value_gate = self.v0.flatten().float() + value_projection.float()
            v = v.float() + (v_first.float() - v.float()) * value_gate.sigmoid()
        return r, w_lr, k, v, a_lr, gate, v_first, local_value

    def _prepare_wkv(self, xr, xw, xk, xv, xa, xg, v_first):
        r, w_lr, k, v, a_lr, gate, v_first, _ = self._project_wkv(
            xr, xw, xk, xv, xa, xg, v_first,
        )
        decay, rate = self._controls(w_lr, a_lr)
        k = self._expand_key(k).float()
        direction = F.normalize(
            (k * self.k_k.flatten().float()).unflatten(-1, (self.num_heads, self.head_size)),
            dim=-1,
        ).flatten(-2)
        k = k * (1.0 + (rate - 1.0) * self.k_a.flatten().float())
        tensors = (r, decay, k, v, -direction, direction * rate, gate, v_first)
        return tuple(t.to(xr.dtype) for t in tensors)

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


class HybridSwaState(NamedTuple):
    row_pos: torch.Tensor
    sink_k: torch.Tensor
    sink_v: torch.Tensor
    sink_pos: torch.Tensor
    win_k: torch.Tensor
    win_v: torch.Tensor
    win_pos: torch.Tensor
    win_w_lr: torch.Tensor
    win_a_lr: torch.Tensor
    win_k_raw: torch.Tensor
    pos_z: torch.Tensor
    win_sal: torch.Tensor
    sal_k: torch.Tensor
    sal_v: torch.Tensor
    sal_pos: torch.Tensor
    sal_score: torch.Tensor
    sal_w_lr: torch.Tensor
    sal_a_lr: torch.Tensor
    sal_k_raw: torch.Tensor


@tilelang.jit
def _accumulate_window(window, sinks):
    rows, size, total = T.dynamic("rows, size, total")

    @T.prim_func
    def kernel(
        Probs: T.Tensor((rows, size, sinks + window + size), "float32"),
        Totals: T.Tensor((rows, total), "float32"),
        offset: T.int32,
    ):
        # Column j is source offset+j-window. Visit only lags 1..window-1.
        with T.Kernel(T.ceildiv(window + size - 2, 128), rows, threads=128) as (block, row):
            j = block * 128 + T.get_thread_binding() + 1
            if j < window + size - 1:
                score = T.alloc_var("float32")
                score = Totals[row, offset + j]
                for t in T.serial(T.max(0, j - window + 1), T.min(size, j)):
                    score += Probs[row, t, sinks + j]
                Totals[row, offset + j] = score

    return kernel


@tilelang.jit
def _eviction_trace(heads, window, capacity, chunk):
    batch, length = T.dynamic("batch, length")
    threads = 32 if capacity <= 1024 else 128
    padded = (capacity + threads - 1) // threads * threads

    @T.prim_func
    def kernel(
        Scores: T.Tensor((batch, heads, length + window), "float32"),
        Old: T.Tensor((batch, heads, capacity), "float32"),
        Bounds: T.Tensor((batch, 2), "int64"),
        Writes: T.Tensor((batch, heads, length), "int64"),
        Updates: T.Tensor((batch, heads, length), "int64"),
        Initial: T.Tensor((batch, heads, T.ceildiv(length, chunk), capacity), "int64"),
        Final: T.Tensor((batch, heads, capacity), "int64"),
    ):
        with T.Kernel(heads, batch, threads=threads) as (h, b):
            priority = T.alloc_fragment((padded,), "float32")
            indices = T.alloc_fragment((padded,), "int32")
            minimum = T.alloc_fragment((1,), "float32")
            index = T.alloc_fragment((1,), "int32")
            sources = T.alloc_shared((capacity,), "int32")
            layout = T.Fragment((padded,), forward_thread_fn=lambda j: j % threads,
                                forward_index_fn=lambda j: j // threads)
            T.annotate_layout({priority: layout, indices: layout})
            for j in T.Parallel(padded):
                if j < capacity:
                    priority[j] = Old[b, h, j]
                    sources[j] = T.if_then_else(Old[b, h, j] >= 0, j, -1)
                else:
                    priority[j] = T.infinity("float32")

            for t in T.serial(length):
                if t % chunk == 0:
                    for j in T.Parallel(capacity):
                        Initial[b, h, t // chunk, j] = sources[j]
                # Reduce the index separately to break ties by the first slot.
                T.reduce_min(priority, minimum, dim=0)
                for j in T.Parallel(padded):
                    indices[j] = T.if_then_else(priority[j] == minimum[0], j, capacity)
                T.reduce_min(indices, index, dim=0)
                evict = t >= Bounds[b, 0] and t < Bounds[b, 1]
                score = Scores[b, h, t]
                take = evict and score > minimum[0]
                for _ in T.Parallel(1):
                    if take:
                        Writes[b, h, t] = sources[index[0]]
                        Updates[b, h, t] = index[0]
                        sources[index[0]] = capacity + t
                    else:
                        Writes[b, h, t] = T.if_then_else(evict, capacity + t, -1)
                        Updates[b, h, t] = capacity
                for j in T.Parallel(padded):
                    if take and j == index[0]:
                        priority[j] = score
            for j in T.Parallel(capacity):
                Final[b, h, j] = sources[j]

    return kernel


_SAL_CHUNK = 64


@T.macro
def _salience_update(logits, value, numerator, maximum, normalizer):
    """Extend one online softmax with a masked tile, retaining an FP32 numerator."""
    rows, cols = logits.shape
    width = value.shape[1]
    peak = T.alloc_fragment((rows,), "float32")
    factor = T.alloc_fragment((rows,), "float32")
    mass = T.alloc_fragment((rows,), "float32")
    high = T.alloc_fragment((rows, cols), "bfloat16")
    low = T.alloc_fragment((rows, cols), "bfloat16")
    T.reduce_max(logits, peak, dim=1)
    for i in T.Parallel(rows):
        peak[i] = T.max(peak[i], maximum[i])
        factor[i] = T.exp(maximum[i] - peak[i])
        maximum[i] = peak[i]
    for i, j in T.Parallel(rows, cols):
        logits[i, j] = T.exp(logits[i, j] - peak[i])
        high[i, j] = T.cast(logits[i, j], "bfloat16")
        low[i, j] = T.cast(logits[i, j] - T.cast(high[i, j], "float32"), "bfloat16")
    T.reduce_sum(logits, mass, dim=1)
    for i in T.Parallel(rows):
        normalizer[i] = normalizer[i] * factor[i] + mass[i]
    for i, d in T.Parallel(rows, width):
        numerator[i, d] *= factor[i]
    T.gemm(high, value, numerator, policy=T.GemmWarpPolicy.FullRow)
    T.gemm(low, value, numerator, policy=T.GemmWarpPolicy.FullRow)


@tilelang.jit
def _salience_window_kernel(heads, groups, width, window, sinks, capacity, scale):
    batch, length = T.dynamic("batch, length")
    rows, cols = _SAL_CHUNK, 32
    query_shape = (batch, length, heads * groups, width)
    history = (batch, heads, capacity + window + length, width)
    sink_shape = (batch, heads, max(sinks, 1), width)

    @T.prim_func
    def kernel(
        Q: T.Tensor(query_shape, "bfloat16"),
        K: T.Tensor(history, "bfloat16"),
        V: T.Tensor(history, "bfloat16"),
        SinkK: T.Tensor(sink_shape, "bfloat16"),
        SinkV: T.Tensor(sink_shape, "bfloat16"),
        Start: T.Tensor((batch,), "int32"),
        Output: T.Tensor(query_shape, "float32"),
        Max: T.Tensor(query_shape[:3], "float32"),
        Sum: T.Tensor(query_shape[:3], "float32"),
    ):
        with T.Kernel(T.ceildiv(length, rows), heads * groups, batch, threads=128) as (c, h, b):
            q = T.alloc_shared((rows, width), "bfloat16")
            k = T.alloc_shared((cols, width), "bfloat16")
            v = T.alloc_shared((cols, width), "bfloat16")
            logits = T.alloc_fragment((rows, cols), "float32")
            out = T.alloc_fragment((rows, width), "float32")
            peak = T.alloc_fragment((rows,), "float32")
            mass = T.alloc_fragment((rows,), "float32")
            first = c * rows
            g = h // groups
            for i, d in T.Parallel(rows, width):
                q[i, d] = T.if_then_else(first + i < length, Q[b, first + i, h, d], 0)
            T.clear(out)
            T.clear(mass)
            # A finite starting max keeps fully masked tiles at zero mass.
            T.fill(peak, T.min_value("float32"))
            # Ring column j denotes absolute position Start + j - window.
            # Process sinks separately and skip their copies in the ring.
            end = window + T.min(length, first + rows)
            begin = T.min(end, T.max(first + 1, window + sinks - Start[b]))
            for tile in T.serial(-T.ceildiv(sinks, cols), T.ceildiv(end - begin, cols)):
                offset = T.if_then_else(tile < 0, sinks, begin) + tile * cols
                for j, d in T.Parallel(cols, width):
                    col = offset + j
                    if tile < 0:
                        k[j, d] = T.if_then_else(col >= 0, SinkK[b, g, col, d], 0)
                        v[j, d] = T.if_then_else(col >= 0, SinkV[b, g, col, d], 0)
                    else:
                        k[j, d] = T.if_then_else(col < end, K[b, g, capacity + col, d], 0)
                        v[j, d] = T.if_then_else(col < end, V[b, g, capacity + col, d], 0)
                T.gemm(q, k, logits, transpose_B=True, clear_accum=True,
                       policy=T.GemmWarpPolicy.FullRow)
                for i, j in T.Parallel(rows, cols):
                    t = first + i
                    col = offset + j
                    valid = T.if_then_else(tile < 0, col >= 0 and col <= Start[b] + t,
                                           col > t and col <= t + window)
                    logits[i, j] = T.if_then_else(valid, logits[i, j] * scale,
                                                  -T.infinity("float32"))
                _salience_update(logits, v, out, peak, mass)
            for i, d in T.Parallel(rows, width):
                if first + i < length:
                    Output[b, first + i, h, d] = out[i, d]
            for i in T.Parallel(rows):
                if first + i < length:
                    Max[b, first + i, h] = peak[i]
                    Sum[b, first + i, h] = mass[i]

    return kernel


@tilelang.jit
def _salience_totals_kernel(heads, groups, width, window, sinks, capacity, scale):
    batch, length = T.dynamic("batch, length")
    keys, steps = 64, 8
    rows = steps * groups

    @T.prim_func
    def kernel(
        Q: T.Tensor((batch, length, heads * groups, width), "bfloat16"),
        K: T.Tensor((batch, heads, capacity + window + length, width), "bfloat16"),
        Start: T.Tensor((batch,), "int32"),
        Mask: T.Tensor((batch, length), "bool"),
        Max: T.Tensor((batch, length, heads * groups), "float32"),
        Sum: T.Tensor((batch, length, heads * groups), "float32"),
        Totals: T.Tensor((batch, heads, window + length), "float32"),
    ):
        with T.Kernel(T.ceildiv(window + length, keys), heads, batch, threads=128) as (c, h, b):
            k = T.alloc_shared((keys, width), "bfloat16")
            q = T.alloc_shared((rows, width), "bfloat16")
            logits = T.alloc_fragment((keys, rows), "float32")
            probs = T.alloc_shared((rows, keys), "float32")
            lane = T.get_thread_binding()
            source = c * keys + lane
            score = T.alloc_var("float32", init=0.0)
            if lane < keys and source < window + length:
                score = Totals[b, h, source]
            for j, d in T.Parallel(keys, width):
                col = c * keys + j
                k[j, d] = T.if_then_else(col < window + length, K[b, h, capacity + col, d], 0)
            # Each key owns its entire sum. Visit only queries with lag in [1, W).
            begin = T.max(0, c * keys - window + 1)
            end = T.min(length, c * keys + keys - 1)
            for tile in T.serial(T.ceildiv(end - begin, steps)):
                first = begin + tile * steps
                for i, d in T.Parallel(rows, width):
                    t = first + i // groups
                    g = h * groups + i % groups
                    q[i, d] = T.if_then_else(t < length, Q[b, t, g, d], 0)
                T.gemm(k, q, logits, transpose_B=True, clear_accum=True)
                for j, i in T.Parallel(keys, rows):
                    t = first + i // groups
                    g = h * groups + i % groups
                    probs[i, j] = T.if_then_else(
                        t < length, T.exp(logits[j, i] * scale - Max[b, t, g]) / Sum[b, t, g], 0,
                    )
                if lane < keys and source >= window + sinks - Start[b]:
                    for i in T.serial(steps):
                        t = first + i
                        if t < length and t < source and source < t + window and Mask[b, t]:
                            contribution = T.alloc_var("float32", init=0.0)
                            for r in T.unroll(groups):
                                contribution += probs[i * groups + r, lane]
                            score += contribution
            if lane < keys and source < window + length:
                Totals[b, h, source] = score

    return kernel


@tilelang.jit
def _eviction_trace_fast(heads, window, capacity):
    batch, length = T.dynamic("batch, length")
    chunk = _SAL_CHUNK
    size = capacity + chunk
    shape = (batch, heads, T.ceildiv(length, chunk), size)
    threads = 32 if capacity <= 1024 else 128
    padded = (capacity + threads - 1) // threads * threads

    @T.prim_func
    def kernel(
        Scores: T.Tensor((batch, heads, window + length), "float32"),
        Old: T.Tensor((batch, heads, capacity), "float32"),
        Bounds: T.Tensor((batch, 2), "int64"),
        Writes: T.Tensor((batch, heads, length), "int64"),
        Source: T.Tensor(shape, "int32"),
        Birth: T.Tensor(shape, "uint8"),
        Death: T.Tensor(shape, "uint8"),
        Final: T.Tensor((batch, heads, capacity), "int64"),
    ):
        with T.Kernel(heads, batch, threads=threads) as (h, b):
            priority = T.alloc_fragment((padded,), "float32")
            indices = T.alloc_fragment((padded,), "int32")
            minimum = T.alloc_fragment((1,), "float32")
            index = T.alloc_fragment((1,), "int32")
            bank = T.alloc_fragment((padded,), "int32")
            refresh = T.alloc_var("bool", init=True)
            layout = T.Fragment((padded,), forward_thread_fn=lambda j: j % threads,
                                forward_index_fn=lambda j: j // threads)
            T.annotate_layout({priority: layout, indices: layout, bank: layout})
            for j in T.Parallel(padded):
                if j < capacity:
                    priority[j] = Old[b, h, j]
                    bank[j] = T.if_then_else(Old[b, h, j] >= 0, j, -1)
                else:
                    priority[j] = T.infinity("float32")

            for c in T.serial(T.ceildiv(length, chunk)):
                for j in T.Parallel(padded):
                    if j < capacity:
                        Source[b, h, c, j] = bank[j]
                        Birth[b, h, c, j] = 0
                        Death[b, h, c, j] = T.if_then_else(bank[j] >= 0, chunk, 0)
                for u in T.Parallel(chunk):
                    Source[b, h, c, capacity + u] = -1
                    Birth[b, h, c, capacity + u] = 0
                    Death[b, h, c, capacity + u] = 0
                T.sync_threads()
                for u in T.serial(T.min(chunk, length - c * chunk)):
                    t = c * chunk + u
                    evict = t >= Bounds[b, 0] and t < Bounds[b, 1]
                    if refresh:
                        T.reduce_min(priority, minimum, dim=0)
                        for j in T.Parallel(padded):
                            indices[j] = T.if_then_else(priority[j] == minimum[0], j, capacity)
                        T.reduce_min(indices, index, dim=0)
                    refresh = evict and Scores[b, h, t] > minimum[0]
                    if refresh:
                        for j in T.Parallel(padded):
                            if j == index[0]:
                                # The slot's owner closes the previous lifetime, even
                                # when that candidate was born earlier in this chunk.
                                old = bank[j]
                                Writes[b, h, t] = old
                                if old >= 0:
                                    prev = T.if_then_else(old < capacity + c * chunk,
                                                          j, old - c * chunk)
                                    Death[b, h, c, prev] = u
                                bank[j] = capacity + t
                                priority[j] = Scores[b, h, t]
                                Source[b, h, c, capacity + u] = capacity + t
                                Birth[b, h, c, capacity + u] = u
                                Death[b, h, c, capacity + u] = chunk
                    else:
                        for _ in T.Parallel(1):
                            Writes[b, h, t] = T.if_then_else(evict, capacity + t, -1)
            for j in T.Parallel(padded):
                if j < capacity:
                    Final[b, h, j] = bank[j]

    return kernel


@tilelang.jit
def _salience_merge_kernel(heads, groups, width, window, capacity, scale):
    batch, length = T.dynamic("batch, length")
    rows, cols = _SAL_CHUNK, 32
    query_shape = (batch, length, heads * groups, width)
    history = (batch, heads, capacity + window + length, width)
    size = capacity + rows
    shape = (batch, heads, T.ceildiv(length, rows), size)

    @T.prim_func
    def kernel(
        Q: T.Tensor(query_shape, "bfloat16"),
        K: T.Tensor(history, "bfloat16"),
        V: T.Tensor(history, "bfloat16"),
        Source: T.Tensor(shape, "int32"),
        Birth: T.Tensor(shape, "uint8"),
        Death: T.Tensor(shape, "uint8"),
        Output: T.Tensor(query_shape, "float32"),
        Max: T.Tensor(query_shape[:3], "float32"),
        Sum: T.Tensor(query_shape[:3], "float32"),
    ):
        with T.Kernel(T.ceildiv(length, rows), heads * groups, batch, threads=128) as (c, h, b):
            q = T.alloc_shared((rows, width), "bfloat16")
            k = T.alloc_shared((cols, width), "bfloat16")
            v = T.alloc_shared((cols, width), "bfloat16")
            source = T.alloc_shared((cols,), "int32")
            birth = T.alloc_shared((cols,), "int32")
            death = T.alloc_shared((cols,), "int32")
            logits = T.alloc_fragment((rows, cols), "float32")
            out = T.alloc_fragment((rows, width), "float32")
            peak = T.alloc_fragment((rows,), "float32")
            mass = T.alloc_fragment((rows,), "float32")
            first = c * rows
            g = h // groups
            for i, d in T.Parallel(rows, width):
                q[i, d] = T.if_then_else(first + i < length, Q[b, first + i, h, d], 0)
            for i, d in T.Parallel(rows, width):
                out[i, d] = T.if_then_else(first + i < length, Output[b, first + i, h, d], 0)
            for i in T.Parallel(rows):
                peak[i] = T.if_then_else(first + i < length, Max[b, first + i, h], 0)
                mass[i] = T.if_then_else(first + i < length, Sum[b, first + i, h], 1)
            for tile in T.serial(T.ceildiv(size, cols)):
                for j in T.Parallel(cols):
                    col = tile * cols + j
                    source[j] = T.if_then_else(col < size, Source[b, g, c, col], -1)
                    birth[j] = T.if_then_else(col < size, T.cast(Birth[b, g, c, col], "int32"), 0)
                    death[j] = T.if_then_else(col < size, T.cast(Death[b, g, c, col], "int32"), 0)
                for j, d in T.Parallel(cols, width):
                    idx = source[j]
                    k[j, d] = T.if_then_else(idx >= 0, K[b, g, idx, d], 0)
                    v[j, d] = T.if_then_else(idx >= 0, V[b, g, idx, d], 0)
                T.gemm(q, k, logits, transpose_B=True, clear_accum=True,
                       policy=T.GemmWarpPolicy.FullRow)
                for i, j in T.Parallel(rows, cols):
                    valid = birth[j] <= i and i < death[j]
                    logits[i, j] = T.if_then_else(valid, logits[i, j] * scale,
                                                  -T.infinity("float32"))
                _salience_update(logits, v, out, peak, mass)
            # Reuse the window buffers for the normalized result and log partition.
            for i, d in T.Parallel(rows, width):
                if first + i < length:
                    Output[b, first + i, h, d] = out[i, d] / mass[i]
            for i in T.Parallel(rows):
                if first + i < length:
                    Max[b, first + i, h] = peak[i] + T.log(mass[i])

    return kernel


class _SalienceTrace(NamedTuple):
    # Source order is [previous salient slots, chronological ring, current tokens].
    writes: torch.Tensor
    candidates: torch.Tensor
    slots: torch.Tensor
    final: torch.Tensor
    scores: torch.Tensor
    win_sal: torch.Tensor

    def mask(self, queries):
        """Sample the exact salient set for a fresh (uncached) document."""
        b, h, length = self.writes.shape
        rows = torch.arange(b, device=queries.device)[:, None, None]
        heads = torch.arange(h, device=queries.device)[None, :, None]
        q = queries[:, None]
        candidates = self.candidates[rows, heads, q // _SAL_CHUNK]
        slots = self.slots[rows, heads, q // _SAL_CHUNK, q % _SAL_CHUNK]
        start = self.final.size(-1) + self.win_sal.size(-1)
        indices = candidates.gather(-1, slots) - start
        # Give empty slots their own column so they cannot erase source zero.
        mask = queries.new_zeros(b, h, queries.size(1), length + 1, dtype=torch.bool)
        return mask.scatter_(-1, (indices + 1).clamp_min(0), True)[..., 1:]


class _Salience(NamedTuple):
    local: torch.Tensor
    log_z: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    trace: _SalienceTrace | None
    state: tuple


def _gather_heads(x, indices):
    """Gather independent token indices for each KV head, preserving gradients."""
    flat = indices.reshape(*indices.shape[:2], -1)
    selected = x.gather(2, flat.unsqueeze(-1).expand(-1, -1, -1, x.size(-1)))
    return selected.view(*indices.shape, x.size(-1))


class _HeavyHitterEvictor(nn.Module):
    """Simulate strict top-M replacement once, without retaining an autograd graph."""

    @torch.no_grad()
    def forward(self, scores, previous, pos, mask, window, sink, capacity):
        b, heads, total = scores.shape
        length = total - window
        chunk = _SAL_CHUNK
        device = scores.device
        counts = mask.sum(1) if mask is not None else pos.new_full((b,), length)
        start = pos[:, 0].expand(b)
        bounds = torch.stack(((window + sink - start).clamp_min(0), counts), -1)
        old = (
            scores.new_full((b, heads, capacity), -1.0) if previous is None else previous.sal_score
        )
        if scores.is_cuda:
            writes = torch.empty(b, heads, length, device=device, dtype=torch.long)
            updates = torch.empty_like(writes)
            initial = writes.new_empty(b, heads, (length + chunk - 1) // chunk, capacity)
            final = writes.new_empty(b, heads, capacity)
            with torch.cuda.device(device):
                _eviction_trace(heads, window, capacity, chunk)(
                    scores, old.contiguous(), bounds.long(), writes, updates, initial, final,
                )
        else:
            # A tuple heap has the same first-minimum tie break as Tensor.min in decode.
            bounds = bounds.tolist()
            stream = torch.cat((old, scores[..., :length]), -1).flatten(0, 1).tolist()
            traces = []
            for i, values in enumerate(stream):
                begin, end = bounds[i // heads]
                heap = [(value, j) for j, value in enumerate(values[:capacity])]
                heapify(heap)
                slots = [j if value >= 0 else -1 for j, value in enumerate(values[:capacity])]
                writes = [-1] * length
                replacements = [capacity] * length
                initial = []
                for t in range(0, length, chunk):
                    initial.extend(slots)
                    for step in range(max(t, begin), min(t + chunk, end)):
                        incoming = capacity + step
                        value = values[incoming]
                        minimum, slot = heap[0]
                        if value > minimum:
                            heapreplace(heap, (value, slot))
                            replacements[step] = slot
                            writes[step], slots[slot] = slots[slot], incoming
                        else:
                            writes[step] = incoming
                traces.append(writes + replacements + initial + slots)
            packed = torch.tensor(traces, device=device, dtype=torch.long).view(b, heads, -1)
            writes, updates, initial, final = packed.split(
                [length, length, packed.size(-1) - 2 * length - capacity, capacity], -1,
            )
            initial = initial.unflatten(-1, (-1, capacity))
        # Within each chunk, candidate M+i is the token evicted at offset i.
        # The latest replacement of a slot wins. The extra column discards rejects.
        evicted = torch.arange(initial.size(2) * chunk, device=device).view(-1, chunk)
        candidates = torch.cat((
            initial, (capacity + evicted.clamp_max(length - 1)).expand(b, heads, -1, -1),
        ), -1)
        updates = F.pad(updates, (0, -length % chunk), value=capacity).unflatten(-1, (-1, chunk))
        slots = torch.arange(capacity + 1, device=device).expand(*updates.shape, -1).clone()
        offsets = capacity + torch.arange(chunk, device=device)
        slots.scatter_(-1, updates[..., None], offsets.expand_as(updates)[..., None])
        slots = slots[..., :capacity].cummax(3).values
        score = torch.cat((old, scores), -1).gather(2, final.clamp_min(0))
        score.masked_fill_(final < 0, -1.0)
        ring = torch.arange(window, device=device)
        last = counts[:, None] + (ring - start[:, None] - counts[:, None]) % window
        win_sal = scores.gather(2, last[:, None].expand(-1, heads, -1))
        return _SalienceTrace(writes, candidates, slots, final, score, win_sal)


class _FastSalienceTrace(NamedTuple):
    writes: torch.Tensor
    source: torch.Tensor
    birth: torch.Tensor
    death: torch.Tensor
    final: torch.Tensor
    scores: torch.Tensor
    win_sal: torch.Tensor

    def mask(self, queries):
        """Sample current-slab sources without expanding all chunks into slots."""
        b, h, length = self.writes.shape
        rows = torch.arange(b, device=queries.device)[:, None, None]
        heads = torch.arange(h, device=queries.device)[None, :, None]
        tile = (rows, heads, queries[:, None] // _SAL_CHUNK)
        u = queries[:, None, :, None] % _SAL_CHUNK
        visible = (self.birth[tile] <= u) & (u < self.death[tile])
        start = self.final.size(-1) + self.win_sal.size(-1)
        indices = self.source[tile].long().masked_fill(~visible, -1) - start
        mask = queries.new_zeros(b, h, queries.size(1), length + 1, dtype=torch.bool)
        return mask.scatter_(-1, (indices + 1).clamp_min(0), True)[..., 1:]


def _eviction_lifetimes_cpu(scores, old, bounds, writes, source, birth, death, final):
    """Cache the first minimum until replacement, tracking the live candidate per slot."""
    chunk = _SAL_CHUNK
    b, heads, length = writes.shape
    capacity = old.size(-1)
    for row in range(b):
        begin, end = bounds[row].tolist()
        for h in range(heads):
            priority = old[row, h].tolist()
            bank = [i if p >= 0 else -1 for i, p in enumerate(priority)]
            incoming = scores[row, h, :length].tolist()
            evicted = [-1] * length
            slot = min(range(capacity), key=priority.__getitem__)
            for c, first in enumerate(range(0, length, chunk)):
                candidates = bank + [-1] * chunk
                born = [0] * (capacity + chunk)
                died = [chunk if j >= 0 else 0 for j in candidates]
                for t in range(max(first, begin), min(first + chunk, end)):
                    if incoming[t] <= priority[slot]:
                        evicted[t] = capacity + t
                        continue
                    u = t - first
                    old_source = evicted[t] = bank[slot]
                    if old_source >= 0:
                        prev = slot if old_source < capacity + first else old_source - first
                        died[prev] = u
                    candidates[capacity + u] = bank[slot] = capacity + t
                    born[capacity + u], died[capacity + u] = u, chunk
                    priority[slot] = incoming[t]
                    slot = min(range(capacity), key=priority.__getitem__)
                source[row, h, c] = source.new_tensor(candidates)
                birth[row, h, c] = birth.new_tensor(born)
                death[row, h, c] = death.new_tensor(died)
            writes[row, h] = writes.new_tensor(evicted)
            final[row, h] = final.new_tensor(bank)


def _salience_trace_fast(scores, previous, pos, mask, window, sink, capacity):
    """Replay source IDs in [old bank | chronological ring | current slab] order."""
    b, heads, total = scores.shape
    length = total - window
    chunk = _SAL_CHUNK
    counts = mask.sum(1) if mask is not None else pos.new_full((b,), length)
    start = pos[:, 0].expand(b)
    bounds = torch.stack(((window + sink - start).clamp_min(0), counts), -1).long()
    old = (scores.new_full((b, heads, capacity), -1.) if previous is None
           else previous.sal_score.contiguous())
    writes = scores.new_empty((b, heads, length), dtype=torch.long)
    final = writes.new_empty(b, heads, capacity)
    shape = (b, heads, (length + chunk - 1) // chunk, capacity + chunk)
    source = scores.new_empty(shape, dtype=torch.int32)
    birth = scores.new_empty(shape, dtype=torch.uint8)
    death = torch.empty_like(birth)
    if scores.is_cuda:
        with torch.cuda.device(scores.device):
            _eviction_trace_fast(heads, window, capacity)(
                scores, old, bounds, writes, source, birth, death, final,
            )
    else:
        _eviction_lifetimes_cpu(scores, old, bounds, writes, source, birth, death, final)
    priority = torch.cat((old, scores), -1).gather(2, final.clamp_min(0))
    priority.masked_fill_(final < 0, -1.)
    ring = torch.arange(window, device=scores.device)
    last = counts[:, None] + (ring - start[:, None] - counts[:, None]) % window
    win_sal = scores.gather(2, last[:, None].expand(-1, heads, -1))
    return _FastSalienceTrace(writes, source, birth, death, final, priority, win_sal)


def _salience_attention_cpu(q, k, v, sink_k, sink_v, pos, mask, previous, ring_pos,
                            totals, window, sinks, capacity, scale):
    """FP32 reference for the window statistics, chronological sums and lifetime merge."""
    b, length, heads, width = q.shape
    h = k.size(1)
    groups = heads // h
    query = q.float().unflatten(2, (h, groups)).transpose(1, 2)
    k, v = k.float(), v.float()
    peak = q.new_empty((b, h, length, groups), dtype=torch.float32)
    mass = torch.empty_like(peak)
    out = peak.new_empty((*peak.shape, width))
    chunk = _SAL_CHUNK
    for first in range(0, length, chunk):
        end = min(first + chunk, length)
        slab = slice(first, end)
        history = slice(capacity + first, capacity + window + end)
        keys = torch.cat((sink_k.float(), k[:, :, history]), 2)
        values = torch.cat((sink_v.float(), v[:, :, history]), 2)
        logits = (query[:, :, slab].flatten(2, 3) @ keys.mT) * scale
        logits = logits.unflatten(2, (end - first, groups))
        t = pos[:, slab, None]
        j = ring_pos[:, None, first:window + end]
        recent = (j >= sinks) & (j <= t) & (t - j < window)
        valid = torch.cat((torch.arange(sinks) <= t, recent), -1)
        logits.masked_fill_(~valid[:, None, :, None], -torch.inf)
        peak[:, :, slab] = logits.amax(-1)
        p = (logits - peak[:, :, slab, :, None]).exp()
        mass[:, :, slab] = p.sum(-1)
        out[:, :, slab] = (p.flatten(2, 3) @ values).unflatten(2, (end - first, groups))
        contribution = (p / mass[:, :, slab, :, None]).sum(3)
        if mask is not None:
            contribution.masked_fill_(~mask[:, None, slab, None], 0)
        for u in range(end - first):
            t = first + u
            totals[..., t + 1:t + window] += contribution[..., u, sinks + u + 1:sinks + u + window]

    trace = _salience_trace_fast(totals, previous, pos, mask, window, sinks, capacity)
    for c, first in enumerate(range(0, length, chunk)):
        size = min(chunk, length - first)
        slab = slice(first, first + size)
        idx = trace.source[:, :, c].long().clamp_min(0)
        u = torch.arange(size)[:, None]
        visible = (trace.birth[:, :, c, None] <= u) & (u < trace.death[:, :, c, None])
        logits = (query[:, :, slab].flatten(2, 3) @ _gather_heads(k, idx).mT) * scale
        logits = logits.unflatten(2, (size, groups)).masked_fill_(~visible.unsqueeze(3), -torch.inf)
        maximum = torch.maximum(peak[:, :, slab], logits.amax(-1))
        factor = (peak[:, :, slab] - maximum).exp()
        p = (logits - maximum[..., None]).exp()
        numerator = (p.flatten(2, 3) @ _gather_heads(v, idx)).unflatten(2, (size, groups))
        denominator = mass[:, :, slab] * factor + p.sum(-1)
        out[:, :, slab] = (out[:, :, slab] * factor[..., None] + numerator) / denominator[..., None]
        peak[:, :, slab] = maximum + denominator.log()
    return out.transpose(1, 2).flatten(2, 3), peak.transpose(1, 2).flatten(2, 3), trace


@torch.no_grad()
def _salience_attention_fast(layer, q, k, v, pos, mask, previous, order, ring_pos):
    b, length, heads, width = q.shape
    h, groups = layer.num_kv_heads, layer.kv_groups
    w, s, m = layer.sliding_window_size, layer.attention_sink_size, layer.heavy_hitter_slots
    scale = layer.attn_scaling
    offset = torch.arange(s, device=q.device) - pos[:, :1]
    index = (m + w + offset.clamp(0, length - 1))[:, None].expand(b, h, -1)

    def sinks(x, old):
        if not s and q.is_cuda:
            # Avoid zero strides in TileLang's signature. No sink tile reads this view.
            return x[:, :, :1]
        current = _gather_heads(x, index)
        if old is None:
            return current
        return torch.where((offset < 0)[:, None, :, None], old, current)

    totals = q.new_zeros((b, h, w + length), dtype=torch.float32)
    if previous is not None:
        totals[..., :w] = previous.win_sal.gather(2, order)
    sink_k = sinks(k, None if previous is None else previous.sink_k)
    sink_v = sinks(v, None if previous is None else previous.sink_v)
    if q.is_cuda:
        with torch.cuda.device(q.device):
            q, k, v, sink_k, sink_v = (
                x.to(torch.bfloat16).contiguous() for x in (q, k, v, sink_k, sink_v)
            )
            start = pos[:, 0].expand(b).int().contiguous()
            valid = q.new_ones((b, length), dtype=torch.bool) if mask is None else mask.contiguous()
            local = q.new_empty(q.shape, dtype=torch.float32)
            log_z = local.new_empty(b, length, heads)
            mass = torch.empty_like(log_z)
            _salience_window_kernel(h, groups, width, w, s, m, scale)(
                q, k, v, sink_k, sink_v, start, local, log_z, mass,
            )
            _salience_totals_kernel(h, groups, width, w, s, m, scale)(
                q, k, start, valid, log_z, mass, totals,
            )
            trace = _salience_trace_fast(totals, previous, pos, mask, w, s, m)
            _salience_merge_kernel(h, groups, width, w, m, scale)(
                q, k, v, trace.source, trace.birth, trace.death, local, log_z, mass,
            )
    else:
        local, log_z, trace = _salience_attention_cpu(
            q, k, v, sink_k, sink_v, pos, mask, previous, ring_pos, totals, w, s, m, scale,
        )
    if mask is not None:
        log_z.masked_fill_(~mask[..., None], 0)
    return local, log_z, trace


class _HeadMLP(nn.Module):
    """Independent scalar corrections for each head."""

    def __init__(self, heads, features):
        super().__init__()
        self.weight_in = nn.Parameter(torch.empty(heads, features, 24))
        self.bias_in = nn.Parameter(torch.zeros(heads, 24))
        self.weight_out = nn.Parameter(torch.zeros(heads, 24))

    def forward(self, features):
        hidden = torch.einsum("bthf,hfm->bthm", features, self.weight_in)
        return (F.silu(hidden + self.bias_in) * self.weight_out).sum(-1)


class _PositiveMass(_HeadMLP):
    def __init__(self, heads, width):
        super().__init__(heads, 13)
        self.q_summary = nn.Parameter(torch.empty(heads, width, 8))
        self.bias = nn.Parameter(torch.zeros(heads))

    def forward(self, log_plus, log_z_l, q, log_n, log_rms):
        summary = torch.einsum("bthd,hdm->bthm", q, self.q_summary)
        stats = torch.stack((log_plus, log_z_l, log_plus - log_z_l, log_n, log_rms), -1)
        return log_plus + super().forward(torch.cat((summary, stats), -1)) + self.bias


class HybridSwaRwkvAttention(GaugeRwkvAttention):
    """Qwen-style Q/K preprocessing and bounded softmax with RWKV-7 recurrence."""

    def __init__(
        self, config, layer_idx, *, qk_norm: bool = False, rope_config: dict | None = None,
        sliding_window_size: int = 0, attention_sink_size: int = 0,
        attn_scaling: float | None = None, norm_eps: float = 1e-6,
        num_kv_heads: int | None = None, recurrent_agqa_rank: int = 0,
        recurrent_on_eviction: bool = False, recurrent_rope: bool = True,
        recurrent_shortcut: bool = True, recurrent_q_rank: int = 0,
        recurrent_write_gate: bool = False, recurrent_router_stats: bool = False,
        recurrent_readout_rank: int = 0, dual_recurrent_state: bool = False,
        heavy_hitter_slots: int = 0,
    ):
        if heavy_hitter_slots < 0:
            raise ValueError("heavy_hitter_slots must be nonnegative")
        if heavy_hitter_slots and (sliding_window_size <= 0 or not recurrent_on_eviction):
            raise ValueError(
                "heavy_hitter_slots requires positive sliding_window_size and recurrent_on_eviction"
            )
        if recurrent_agqa_rank < 0:
            raise ValueError("recurrent_agqa_rank must be nonnegative")
        if recurrent_q_rank < 0:
            raise ValueError("recurrent_q_rank must be nonnegative")
        if recurrent_readout_rank < 0:
            raise ValueError("recurrent_readout_rank must be nonnegative")
        if dual_recurrent_state and sliding_window_size <= 0:
            raise ValueError("dual_recurrent_state requires a positive sliding_window_size")
        super().__init__(config, layer_idx)
        self.num_kv_heads = self.num_heads if num_kv_heads is None else num_kv_heads
        if self.num_kv_heads <= 0 or self.num_heads % self.num_kv_heads:
            raise ValueError("num_kv_heads must divide num_heads")
        self.kv_groups = self.num_heads // self.num_kv_heads
        kv_width = self.num_kv_heads * self.head_size
        if self.kv_groups > 1:
            self.k_proj = nn.Linear(self.hidden_size, kv_width, bias=False)
            self.v_proj = nn.Linear(self.hidden_size, kv_width, bias=False)
        self.q_norm = Qwen3_5RMSNorm(self.head_size, eps=norm_eps) if qk_norm else None
        self.k_norm = Qwen3_5RMSNorm(self.head_size, eps=norm_eps) if qk_norm else None
        self.rotary = (
            Qwen3_5TextRotaryEmbedding(Qwen3_5TextConfig.from_dict(rope_config))
            if rope_config is not None else None
        )
        self.sliding_window_size = sliding_window_size
        self.attention_sink_size = attention_sink_size
        self.heavy_hitter_slots = heavy_hitter_slots
        self.recurrent_start = sliding_window_size + attention_sink_size + heavy_hitter_slots
        self.recurrent_on_eviction = recurrent_on_eviction and sliding_window_size > 0
        self.recurrent_rope = recurrent_rope
        self.recurrent_shortcut = recurrent_shortcut
        self.attn_scaling = self.head_size ** -0.5 if attn_scaling is None else attn_scaling
        self.recurrent_router = (
            nn.Linear(self.hidden_size, self.num_heads) if sliding_window_size else None
        )
        self.recurrent_router_stats = (
            nn.Parameter(torch.zeros(self.num_heads, 3))
            if recurrent_router_stats and sliding_window_size else None
        )
        self.recurrent_agqa_rank = recurrent_agqa_rank if self.kv_groups > 1 else 0
        if self.recurrent_agqa_rank:
            self.recurrent_k_down = nn.Linear(kv_width, recurrent_agqa_rank, bias=False)
            self.recurrent_k_up = nn.Linear(recurrent_agqa_rank, self.tmix_hidden_size, bias=False)
            self.recurrent_v_down = nn.Linear(kv_width, recurrent_agqa_rank, bias=False)
            self.recurrent_v_up = nn.Linear(recurrent_agqa_rank, self.tmix_hidden_size, bias=False)
            self._initialize_far_agqa()
        self.recurrent_q_rank = recurrent_q_rank
        if recurrent_q_rank:
            self.recurrent_q_down = nn.Parameter(
                torch.empty(self.num_heads, self.head_size, recurrent_q_rank)
            )
            self.recurrent_q_up = nn.Parameter(
                torch.zeros(self.num_heads, recurrent_q_rank, self.head_size)
            )
            self._initialize_far_q()
        self.recurrent_readout_rank = recurrent_readout_rank
        if recurrent_readout_rank:
            shape = (self.num_heads, self.head_size, recurrent_readout_rank)
            self.recurrent_readout_a = nn.Parameter(torch.empty(shape))
            self.recurrent_readout_c = nn.Parameter(torch.empty(shape))
            self.recurrent_readout_b = nn.Parameter(
                torch.zeros(self.num_heads, recurrent_readout_rank, self.head_size)
            )
            self._initialize_far_readout()
        self.recurrent_write_gate = None
        if recurrent_write_gate:
            self.recurrent_write_gate = nn.Linear(
                self.w1.shape[1] + self.a1.shape[1], self.num_heads,
            )
            nn.init.zeros_(self.recurrent_write_gate.weight)
            nn.init.zeros_(self.recurrent_write_gate.bias)
        if heavy_hitter_slots:
            self.heavy_hitter_evictor = _HeavyHitterEvictor()
        self.dual_recurrent_state = dual_recurrent_state
        if dual_recurrent_state:
            h, d = self.num_heads, self.head_size
            self.kernel_state_mu_k = nn.Parameter(torch.zeros(h, d))
            self.kernel_state_p = nn.Parameter(torch.empty(h, d, d))
            self.kernel_state_wq = nn.Parameter(torch.empty(h, d, d))
            self.kernel_state_bq = nn.Parameter(torch.zeros(h, d))
            self.kernel_state_c = nn.Parameter(torch.zeros(h, d))
            self.kernel_state_b = nn.Parameter(torch.zeros(h))
            self.kernel_state_mass = _PositiveMass(h, d)
            self.kernel_state_content = _HeadMLP(h, 9)
            self.kernel_state_content_logit = nn.Parameter(torch.zeros(h))
            self.kernel_state_res = _HeadMLP(h, 9)
            self.kernel_state_res_logit = nn.Parameter(torch.empty(h))
            self._initialize_kernel_state()

    @torch.no_grad()
    def _initialize_kernel_state(self):
        if self.kernel_state_p.is_meta:
            return
        generator = torch.Generator(device="cpu").manual_seed(0)
        for name, param in self.named_parameters():
            if not name.startswith("kernel_state_"):
                continue
            if param.ndim == 3:
                scale = (
                    0.01 if name in ("kernel_state_p", "kernel_state_wq") else param.size(1) ** -0.5
                )
                weight = torch.randn(
                    param.shape, device="cpu", generator=generator, dtype=torch.float32,
                )
                param.copy_(weight * scale)
            else:
                param.fill_(-10.0 if param is self.kernel_state_res_logit else 0.0)

    def _positive_query(self, q):
        q = q.float()
        logits = torch.einsum("bthd,hdj->bthj", q, self.kernel_state_wq)
        pi = (logits + self.kernel_state_bq).softmax(-1)
        scale = self.kernel_state_mu_k * self.head_size ** -0.5 + self.kernel_state_c
        log_scale = (q * scale).sum(-1) + self.kernel_state_b
        return pi, log_scale.clamp(-20, 20)

    def _positive_key(self, k):
        centered = k.float() - self.kernel_state_mu_k
        logits = torch.einsum("bthd,hjd->bthj", centered, self.kernel_state_p)
        return (logits * self.head_size ** -0.5).clamp(-20, 20).exp()

    def _positive_writes(self, k, v, pos, mask, previous):
        # Read the native rotated key and value before overwriting the old ring slot.
        window = self.sliding_window_size
        n = min(window, k.size(1))
        valid = pos >= window + self.attention_sink_size
        if mask is not None:
            valid = valid & mask
        if previous is None:
            k, v = (F.pad(t[:, :-window], (0, 0, 0, 0, n, 0)) for t in (k, v))
        else:
            rows = torch.arange(len(k), device=k.device)[:, None]
            slots = pos[:, :n] % window
            old = previous.win_k[rows, :, slots], previous.win_v[rows, :, slots]
            k, v = old if n == k.size(1) else (
                torch.cat((prefix, current[:, :-window]), 1)
                for prefix, current in zip(old, (k, v), strict=True)
            )
        if self.kv_groups > 1:
            k = k.repeat_interleave(self.kv_groups, dim=2)
            v = v.repeat_interleave(self.kv_groups, dim=2)
        inactive = ~valid[..., None, None]
        return self._positive_key(k).masked_fill(inactive, 0), v.masked_fill(inactive, 0)

    @staticmethod
    def _positive_read(pi, log_scale, phi, raw, previous, step_fast):
        # exp(log_scale) cancels in the conditional read. Keep it in log space for mass.
        if step_fast:
            next_z = previous.pos_z.add_(phi[:, 0])
            z = next_z[:, None]
        else:
            z = phi.cumsum(dim=1)
            if previous is not None:
                z = z + previous.pos_z[:, None]
            next_z = z[:, -1].clone()
        denom = (pi * z).sum(-1)
        positive = raw.float() / denom.clamp_min(1e-8).unsqueeze(-1)
        return positive, log_scale + (denom + 1e-8).log(), next_z

    def _positive_route(self, log_z_f, log_plus, log_z_l, router, local, far, positive):
        mass = (log_z_f - log_z_l).sigmoid().unsqueeze(-1)
        delta_r, delta_p = far - local, positive - local
        geometry = torch.stack((
            router, log_plus, log_z_l, log_plus - log_z_l,
            delta_r.norm(dim=-1).log1p(), delta_p.norm(dim=-1).log1p(),
            F.cosine_similarity(delta_r, delta_p, dim=-1),
            far.norm(dim=-1).log1p(), positive.norm(dim=-1).log1p(),
        ), dim=-1)
        beta = (self.kernel_state_content_logit + self.kernel_state_content(geometry)).sigmoid()
        residual = (self.kernel_state_res_logit + self.kernel_state_res(geometry)).sigmoid()
        candidate = torch.lerp(local, torch.lerp(far, positive, beta.unsqueeze(-1)), mass)
        return candidate, residual.unsqueeze(-1)

    @torch.no_grad()
    def _initialize_far_q(self):
        generator = torch.Generator(device="cpu").manual_seed(0)
        weight = torch.randn(
            self.recurrent_q_down.shape, generator=generator, device="cpu", dtype=torch.float32,
        )
        self.recurrent_q_down.copy_(weight * 0.01)
        nn.init.zeros_(self.recurrent_q_up)

    @torch.no_grad()
    def _initialize_far_readout(self):
        generator = torch.Generator(device="cpu").manual_seed(0)
        for param in (self.recurrent_readout_a, self.recurrent_readout_c):
            weight = torch.randn(
                param.shape, generator=generator, device="cpu", dtype=torch.float32,
            )
            param.copy_(weight * 0.01)
        nn.init.zeros_(self.recurrent_readout_b)

    def _far_readout(self, far, q_far):
        if not self.recurrent_readout_rank:
            return far
        dtype = self.recurrent_readout_a.dtype
        bias = self.g_norm.bias.reshape(1, 1, self.num_heads, self.head_size)
        centered = far.to(dtype) - bias.to(dtype)
        gate = F.silu(torch.einsum("bthd,hdr->bthr", q_far.to(dtype), self.recurrent_readout_c))
        proj = torch.einsum("bthd,hdr->bthr", centered, self.recurrent_readout_a)
        delta = torch.einsum("bthr,hrd->bthd", gate * proj, self.recurrent_readout_b)
        return far + delta.to(far.dtype)

    @torch.no_grad()
    def _initialize_far_agqa(self):
        # Zero increments still need nonzero inputs to train the up projections on step one.
        generator = torch.Generator(device="cpu").manual_seed(0)
        for down, up in (
            (self.recurrent_k_down, self.recurrent_k_up),
            (self.recurrent_v_down, self.recurrent_v_up),
        ):
            weight = torch.randn(
                down.weight.shape, generator=generator, device="cpu", dtype=torch.float32,
            )
            down.weight.copy_(weight * 0.01)
            nn.init.zeros_(up.weight)

    def _far_query(self, q):
        if not self.recurrent_q_rank:
            return q
        q_f = q.to(self.recurrent_q_down.dtype)
        h = F.silu(torch.einsum("bthd,hdr->bthr", q_f, self.recurrent_q_down))
        return q + torch.einsum("bthr,hrd->bthd", h, self.recurrent_q_up).to(q.dtype)

    def _far_key(self, key):
        key_rwkv = key.repeat_interleave(self.kv_groups, dim=-2) if self.kv_groups > 1 else key
        if self.recurrent_agqa_rank:
            shared_key = key.flatten(-2).to(self.recurrent_k_down.weight.dtype)
            increment = self.recurrent_k_up(F.silu(self.recurrent_k_down(shared_key)))
            key_rwkv = key_rwkv + increment.to(key_rwkv.dtype).unflatten(
                -1, (self.num_heads, self.head_size),
            )
        return key_rwkv

    def _expand_key(self, key):
        return self._far_key(key.unflatten(-1, (self.num_kv_heads, self.head_size))).flatten(-2)

    def _expand_value(self, value):
        if self.kv_groups == 1:
            return value
        expanded = value.unflatten(-1, (self.num_kv_heads, self.head_size)).repeat_interleave(
            self.kv_groups, dim=-2,
        ).flatten(-2)
        if self.recurrent_agqa_rank:
            shared_value = value.to(self.recurrent_v_down.weight.dtype)
            increment = self.recurrent_v_up(F.silu(self.recurrent_v_down(shared_value)))
            expanded = expanded + increment.to(expanded.dtype)
        return expanded

    def _apply(self, fn, recurse=True):
        if self.rotary is None or self.rotary.inv_freq.is_meta:
            return super()._apply(fn, recurse)
        inv_freq, original = self.rotary.inv_freq, self.rotary.original_inv_freq
        super()._apply(fn, recurse)
        self.rotary.inv_freq = inv_freq.to(device=self.rotary.inv_freq.device)
        self.rotary.original_inv_freq = original.to(device=self.rotary.original_inv_freq.device)
        return self

    @staticmethod
    def _far_rotary(x, rotary):
        cos, sin = rotary
        dim = cos.shape[-1]
        rotated = x[..., :dim] * cos.unsqueeze(2) + rotate_half(x[..., :dim]) * sin.unsqueeze(2)
        return torch.cat((rotated, x[..., dim:]), dim=-1)

    def _gate_write(self, write, w_lr, a_lr):
        if self.recurrent_write_gate is None:
            return write
        gate = self.recurrent_write_gate
        ctrl = torch.cat((w_lr, a_lr), dim=-1).to(gate.weight.dtype)
        if ctrl.ndim == 4:
            weight = gate.weight.unflatten(0, (self.num_kv_heads, self.kv_groups))
            logits = torch.einsum("bthd,hgd->bthg", ctrl, weight).flatten(2) + gate.bias
        else:
            logits = gate(ctrl)
        omega = 2.0 * logits.float().sigmoid()
        return write * omega.unsqueeze(-1)

    def _write_inputs(self, key, value, w_lr, a_lr, rotary, dtype):
        # AGQA operates before rotation, including when reconstructing an evicted key.
        key = self._far_key(key)
        if rotary is not None:
            key = self._far_rotary(key, rotary)
        return self._write_vectors(key, value, w_lr, a_lr, dtype)

    def _write_vectors(self, key, value, w_lr, a_lr, dtype):
        shape = (self.num_heads, self.head_size)
        if w_lr.ndim == 4:
            # Each KV head can receive a different source during salience eviction.
            def project(x, weight):
                blocks = weight.unflatten(1, (self.num_kv_heads, self.kv_groups * self.head_size))
                return torch.einsum("bthr,rhf->bthf", x, blocks).flatten(2)

            decay = project(w_lr, self.w2)
            rate = (self.a0.flatten().float() + project(a_lr, self.a2).float()).sigmoid()
            rate = rate.to(self.a0.dtype).float()
        else:
            decay, rate = self._controls(w_lr, a_lr)
        direction = F.normalize(key.float() * self.k_k.float().reshape(shape), dim=-1)
        rate = rate.unflatten(-1, shape)
        write = key.float() * (1 + (rate - 1) * self.k_a.float().reshape(shape))
        write = self._gate_write(write, w_lr, a_lr)
        return tuple(t.to(dtype) for t in (
            decay, write.flatten(-2), value, -direction.flatten(-2), (direction * rate).flatten(-2),
        ))

    def _evicted_writes(self, hidden, pos, previous, writes):
        # Positions are compacted before projection. The first W sources belong to
        # the previous ring, then source t-W is in the current chunk.
        window = self.sliding_window_size
        n = min(window, hidden.shape[1])
        valid = pos >= window + self.attention_sink_size
        if previous is None:
            writes = tuple(F.pad(t[:, :-window], (0, 0, n, 0)) for t in writes)
        else:
            rows = torch.arange(len(hidden), device=hidden.device)[:, None]
            slots = pos[:, :n] % window
            old_pos = previous.win_pos[rows, slots]
            present = valid[:, :n] & (old_pos >= self.attention_sink_size)
            valid = present if n == hidden.shape[1] else torch.cat((present, valid[:, n:]), dim=1)
            keys = previous.win_k_raw if previous.win_k_raw.size(-1) else previous.win_k
            rotary = None
            if self.rotary is not None and self.recurrent_rope and self.recurrent_agqa_rank:
                rotary = self.rotary(hidden, old_pos.clamp_min(0))
            old = self._write_inputs(
                keys[rows, :, slots],
                self._expand_value(previous.win_v[rows, :, slots].flatten(-2)),
                previous.win_w_lr[rows, slots], previous.win_a_lr[rows, slots],
                rotary, hidden.dtype,
            )
            writes = old if n == hidden.shape[1] else tuple(
                torch.cat((prefix, current[:, :-window]), dim=1)
                for prefix, current in zip(old, writes, strict=True)
            )
        return tuple(
            tensor.masked_fill(~valid[..., None], -torch.inf if index == 0 else 0)
            for index, tensor in enumerate(writes)
        )

    def _salience_prefill(self, q, k, v, controls, pos, mask, previous):
        b, length = q.shape[:2]
        h, w, m = self.num_kv_heads, self.sliding_window_size, self.heavy_hitter_slots
        pos = pos.expand(b, -1)
        start = pos[:, 0]
        order = (start[:, None] + torch.arange(w, device=q.device)) % w
        order = order[:, None].expand(-1, h, -1)

        def history(x, name):
            if x.ndim == 3:
                x = x[:, None].expand(-1, h, -1, -1)
            else:
                x = x.transpose(1, 2)
            if previous is None:
                return F.pad(x, (0, 0, m + w, 0))
            old = getattr(previous, "win_" + name)
            if old.ndim == 3:
                old = old[:, None].expand(-1, h, -1, -1)
            return torch.cat((getattr(previous, "sal_" + name), _gather_heads(old, order), x), 2)

        keys, values = history(k, "k"), history(v, "v")
        ring_pos = start[:, None] + torch.arange(-w, length, device=q.device)
        local, log_z, trace = self._salience_attention(
            q, keys, values, pos, mask, previous, order, ring_pos,
        )
        past = pos.new_full((b, h, m), -1) if previous is None else previous.sal_pos
        positions = torch.cat((past, ring_pos[:, None].expand(-1, h, -1)), 2)
        sal_pos = positions.gather(2, trace.final.clamp_min(0)).masked_fill(trace.final < 0, -1)
        final, writes = [], []
        for x in (keys, values, *(history(t, name) for t, name in zip(
            controls, ("w_lr", "a_lr", "k_raw"), strict=True,
        ))):
            final.append(_gather_heads(x, trace.final.clamp_min(0)).masked_fill(
                (trace.final < 0)[..., None], 0,
            ))
            writes.append(_gather_heads(x, trace.writes.clamp_min(0)).transpose(1, 2))
        state = (trace.win_sal, *final[:2], sal_pos, trace.scores, *final[2:])
        data = _Salience(local, log_z, *writes[:2], trace, state)
        return writes, trace.writes.transpose(1, 2) >= 0, data

    def _salience_attention(self, q, k, v, pos, mask, previous, order, ring_pos, *,
                            physical_order=False, fast: bool = False):
        if fast:
            return _salience_attention_fast(self, q, k, v, pos, mask, previous, order, ring_pos)
        b, length = q.shape[:2]
        h, g = self.num_kv_heads, self.kv_groups
        w, s, m = self.sliding_window_size, self.attention_sink_size, self.heavy_hitter_slots
        sink = torch.arange(s, device=q.device)
        offset = sink - pos[:, :1]
        index = m + w + offset.clamp(0, length - 1)

        def with_sinks(x, old):
            if not s:
                return x.float()
            current = _gather_heads(x, index[:, None].expand(-1, h, -1))
            sinks = torch.where((offset < 0)[:, None, :, None], old, current)
            return torch.cat((sinks, x), 2).float()

        query = q.unflatten(2, (h, g)).transpose(1, 2).float().contiguous()
        key = with_sinks(k, 0 if previous is None else previous.sink_k)

        # Batch eight 64-query chunks so their overlapping windows share K/V.
        block = 8 * _SAL_CHUNK
        offsets = torch.arange(min(block, length), device=q.device)
        lag = offsets[:, None] - torch.arange(-w, len(offsets), device=q.device)
        window = (lag >= 0) & (lag < w)
        bank = torch.arange(m, device=q.device)
        ring = torch.arange(s + m, s + m + w + length, device=q.device)
        if physical_order:
            physical = torch.arange(w, device=q.device)

        def scores(i, end, trace=None):
            # Window column j is evicted at query i+j, so it can later serve
            # as a salient source without gathering a second copy.
            valid = window[:end - i, :w + end - i] & (ring_pos[:, None, i:w + end] >= s)
            valid = valid[:, None].expand(-1, h, -1, -1)
            sources = [sink.expand(b, h, -1)]
            if trace is not None:
                tiles = slice(i // _SAL_CHUNK, (i + block) // _SAL_CHUNK)
                cand = trace.candidates[:, :, tiles]
                sources.append(s + cand[:, :, 0, :m].clamp_min(0))
                slots = trace.slots[:, :, tiles]
                live = cand.unsqueeze(3).expand(-1, -1, -1, _SAL_CHUNK, -1).gather(-1, slots)
                live = live.flatten(2, 3)[:, :, :end - i]
                # A slot holds either its initial source or an eviction from this block.
                indices = torch.where(live < m + i, bank, live - i)
                valid = F.pad(valid, (m, 0)).scatter_(-1, indices, live >= 0)
            sources.append(ring[i:w + end].expand(b, h, -1))
            sources = torch.cat(sources, -1)
            sinks = (sink <= pos[:, i:end, None])[:, None].expand(-1, h, -1, -1)
            valid = torch.cat((sinks, valid), -1)
            rows = query[:, :, i:end].flatten(2, 3)
            logits = (rows @ _gather_heads(key, sources).mT).unflatten(2, (end - i, g))
            logits = (logits * self.attn_scaling).masked_fill_(~valid.unsqueeze(3), -torch.inf)
            layout = None
            if physical_order:
                # Reduce in decode order. Block boundaries otherwise change both
                # the number of softmax columns and the position of live sources.
                recent = w + offsets[:end - i, None] - (pos[:, i:end, None] - physical) % w
                layout = [sink.expand(b, h, end - i, -1),
                          (s + recent[:, None]).expand(-1, h, -1, -1)]
                if trace is not None:
                    layout[1] = layout[1] + m
                    layout.append(s + indices)
                layout = torch.cat(layout, -1)
                logits = logits.gather(-1, layout.unsqueeze(3).expand(-1, -1, -1, g, -1))
            return logits, sources, layout

        # Accumulate each source in query order, including any carried ring score.
        # The temporary probabilities cover only the current block of queries.
        with torch.no_grad():
            totals = query.new_zeros(b, h, length + w)
            if previous is not None:
                totals[..., :w] = previous.win_sal.gather(2, order)
            size = 2 * _SAL_CHUNK
            for i in range(0, length, size):
                if w == 1:  # No non-self window entries.
                    break
                end = min(i + size, length)
                logits, _, layout = scores(i, end)
                probs = logits.softmax(-1).sum(3)
                if physical_order:
                    chronological = probs.new_zeros(b, h, end - i, s + w + end - i)
                    probs = chronological.scatter_(-1, layout, probs)
                if mask is not None:
                    probs.masked_fill_(~mask[:, None, i:end, None], 0)
                if probs.is_cuda:
                    with torch.cuda.device(q.device):
                        _accumulate_window(w, s)(probs.flatten(0, 1), totals.flatten(0, 1), i)
                else:
                    for t in range(end - i):
                        # Skip the evicted source and the diagonal (self).
                        totals[..., i + t + 1:i + t + w] += probs[..., t, s + t + 1:s + t + w]
                del logits, probs
            trace = self.heavy_hitter_evictor(totals, previous, pos, mask, w, s, m)

        # Replay the live slots for each query, including multiple replacements
        # of the same slot within one chunk.
        local_grad = q.requires_grad or k.requires_grad or v.requires_grad
        if previous is not None:
            local_grad = local_grad or any(t.requires_grad for t in previous)
        with torch.set_grad_enabled(torch.is_grad_enabled() and local_grad):
            value = with_sinks(v, 0 if previous is None else previous.sink_v)
            chunks, normalizers = [], []
            for i in range(0, length, block):
                end = min(i + block, length)
                logits, sources, layout = scores(i, end, trace)
                normalizers.append(logits.logsumexp(-1).transpose(1, 2))
                probs = logits.softmax(-1)
                if physical_order:
                    # Only materialize a tile of per-query values at a time.
                    selected = sources.unsqueeze(2).expand(-1, -1, end - i, -1).gather(-1, layout)
                    for j in range(0, end - i, _SAL_CHUNK):
                        tile = slice(j, j + _SAL_CHUNK)
                        local = probs[:, :, tile] @ _gather_heads(value, selected[:, :, tile])
                        chunks.append(local.transpose(1, 2))
                else:
                    local = probs.flatten(2, 3) @ _gather_heads(value, sources)
                    chunks.append(local.unflatten(2, (end - i, g)).transpose(1, 2))
            local = torch.cat(chunks, 1).flatten(2, 3)
            log_z = torch.cat(normalizers, 1).flatten(2, 3)
            if mask is not None:
                log_z = log_z.masked_fill(~mask[..., None], 0)
        return local, log_z, trace

    def _salience_step(self, q, k, v, controls, state):
        b = len(q)
        w, s = self.sliding_window_size, self.attention_sink_size
        rows = torch.arange(b, device=q.device)
        slot = state.row_pos % w
        score = state.win_sal[rows, :, slot]
        minimum, index = state.sal_score.min(-1)
        take = (state.row_pos[:, None] >= w + s) & (score > minimum)
        idx = index.unsqueeze(-1)
        displaced = state.sal_pos.gather(2, idx).squeeze(-1)
        valid = (state.row_pos[:, None] >= w + s) & (~take | (displaced >= 0))
        incoming = state.win_pos[rows, slot, None]
        state.sal_pos.scatter_(2, idx, torch.where(take, incoming, displaced).unsqueeze(-1))
        state.sal_score.scatter_(2, idx, torch.where(take, score, minimum).unsqueeze(-1))
        writes = []
        for name in ("k", "v", "w_lr", "a_lr", "k_raw"):
            ring = getattr(state, "win_" + name)
            bank = getattr(state, "sal_" + name)
            evicted = ring[rows, :, slot] if ring.ndim == 4 else ring[rows, slot, None]
            old = _gather_heads(bank, idx).squeeze(2)
            new = torch.where(take[..., None], evicted, old)
            writes.append(torch.where(take[..., None], old, evicted)[:, None])
            bank.scatter_(2, idx[..., None].expand(-1, -1, -1, bank.size(-1)), new.unsqueeze(2))

        self._update_frontend_state_step(k, v, state, controls)
        local, log_z = self._local_attention_step(q, state, slot)
        return writes, valid[:, None], _Salience(local, log_z, *writes[:2], None, ())

    def _salience_writes(self, sources, valid, dtype):
        # KV heads may now be writing completely different tokens. Use only the
        # matching input and output block of each AGQA adapter.
        key, value, w_lr, a_lr, raw = sources
        h, g, d = self.num_kv_heads, self.kv_groups, self.head_size

        def expand(x, name):
            base = x.unsqueeze(-2).expand(-1, -1, -1, g, -1).flatten(-2)
            if self.recurrent_agqa_rank:
                down = getattr(self, f"recurrent_{name}_down").weight.unflatten(1, (h, d))
                up = getattr(self, f"recurrent_{name}_up").weight.unflatten(0, (h, g * d))
                z = torch.einsum("bthd,rhd->bthr", x.to(down), down)
                delta = torch.einsum("bthr,hfr->bthf", F.silu(z), up)
                base = base + delta.to(base.dtype)
            return base.flatten(2)

        key = expand(key if self.recurrent_rope else raw, "k").unflatten(-1, (self.num_heads, d))
        writes = self._write_vectors(key, expand(value, "v"), w_lr, a_lr, dtype)
        inactive = ~valid.repeat_interleave(g * d, -1)
        return tuple(
            x.masked_fill(inactive, -torch.inf if i == 0 else 0)
            for i, x in enumerate(writes)
        )

    def _frontend_inputs(
        self, hidden, pos, v_first, shift=None, previous=None, *, mask=None, step_fast=False,
        return_salience=False,
    ):
        shifted = _shift_inputs(self, hidden, shift)
        q, w_lr, key, value, a_lr, gate, first, local_value = self._project_wkv(
            *shifted, v_first, mix_value=not self.recurrent_on_eviction,
        )
        shape = (self.num_heads, self.head_size)
        kv_shape = (self.num_kv_heads, self.head_size)
        q, key = q.unflatten(-1, shape), key.unflatten(-1, kv_shape)
        if self.q_norm is not None:
            q, key = self.q_norm(q), self.k_norm(key)
        q_far, key_far = self._far_query(q), key
        raw_key = key
        far_rotary = None
        if self.rotary is not None:
            rotary = self.rotary(hidden, pos)
            q, key = apply_rotary_pos_emb(q, key, *rotary, unsqueeze_dim=2)
            if self.recurrent_rope:
                q_far = self._far_rotary(q_far, rotary) if self.recurrent_q_rank else q
                if self.recurrent_agqa_rank:
                    far_rotary = rotary
                else:
                    key_far = key
        if self.heavy_hitter_slots:
            v = local_value.unflatten(-1, kv_shape)
            controls = (w_lr, a_lr, key[..., :0] if self.recurrent_rope else raw_key)
            with torch.autocast(device_type=hidden.device.type, enabled=False):
                if step_fast:
                    sources, valid, data = self._salience_step(q, key, v, controls, previous)
                else:
                    sources, valid, data = self._salience_prefill(
                        q, key, v, controls, pos, mask, previous,
                    )
                writes = self._salience_writes(sources, valid, hidden.dtype)
            shortcut = (None, None)
            if self.recurrent_shortcut:
                shortcut = self._write_inputs(
                    key_far, value, w_lr, a_lr, far_rotary, hidden.dtype,
                )[1:3]
            inputs = (q_far.flatten(-2).to(hidden.dtype), *writes)
            result = (inputs, gate, first, q, key, v, controls, shortcut)
            return (*result, data) if return_salience else result
        # Zero-width tensors keep cache operations uniform without allocating unused rings.
        if self.recurrent_on_eviction:
            raw_key = key_far if key_far is not key else key[..., :0]
            controls = (w_lr, a_lr, raw_key)
        else:
            controls = (w_lr[..., :0], a_lr[..., :0], key[..., :0])

        # Short cached chunks can draw all writes from the ring. The optional
        # shortcut always uses the current token, independently of the scan.
        from_ring = self.recurrent_on_eviction and previous is not None
        writes = ()
        if self.recurrent_shortcut or not from_ring or hidden.shape[1] > self.sliding_window_size:
            writes = self._write_inputs(key_far, value, w_lr, a_lr, far_rotary, hidden.dtype)
        shortcut = writes[1:3] if self.recurrent_shortcut else (None, None)
        if self.recurrent_on_eviction:
            writes = self._evicted_writes(hidden, pos, previous, writes)
        inputs = (q_far.flatten(-2).to(hidden.dtype), *writes)
        v = local_value.unflatten(-1, kv_shape)
        result = (inputs, gate, first, q, key, v, controls, shortcut)
        return (*result, None) if return_salience else result

    def _scan(self, inputs, hidden, state=None, cache=None, mask=None, *, positive=None):
        flash = hidden.is_cuda and hidden.dtype == torch.bfloat16
        training = torch.is_grad_enabled()
        heads = self.num_heads
        bias = self.w0.flatten()
        if mask is not None:
            # Compacted inactive tokens are identity transitions with no write.
            active = mask.unsqueeze(-1)
            inputs = tuple(
                tensor.masked_fill(~active, -torch.inf if index == 1 else 0)
                for index, tensor in enumerate(inputs)
            )
        if positive is not None:
            pi, phi, value = positive
            zeros = torch.zeros_like(inputs[0])
            additive = (pi.flatten(-2), zeros, phi.flatten(-2), value.flatten(-2), zeros, zeros)
            inputs = tuple(
                torch.cat((base, extra.to(base.dtype) if flash else extra), -1)
                for base, extra in zip(inputs, additive, strict=True)
            )
            # A finite saturated bias gives unit retention and a finite backward pass.
            bias = torch.cat((bias, torch.full_like(bias, -100.0)))
            heads *= 2
        if flash:
            backend = load_flash_rwkv2()
            if cache is not None and not training:
                shape = (-1, heads, self.head_size)
                raw = cache.recurrent_forward(
                    backend, *(t.reshape(shape).contiguous() for t in inputs), state,
                    bias,
                    cache.recurrent_metadata(backend, *hidden.shape[:2], hidden.device),
                )
                return raw, None
            result = backend.pretrain_tmix_wkv7_recurrent_bf16(
                *(t.contiguous() for t in inputs), head_size=self.head_size,
                initial_state=state, return_final_state=state is not None,
                decay_bias=bias, decay_scale=self.config.decay_scale,
            )
            return result if state is not None else (result, None)
        r, decay, k, v, left, right = inputs
        decay = -self.config.decay_scale * (decay.float() + bias.float()).sigmoid()
        shape = (heads, self.head_size)
        raw, next_state = dplr_scan(
            *(t.unflatten(-1, shape) for t in (r, k, v, left, right, decay)),
            None if state is None else state.transpose(-1, -2),
        )
        return raw, next_state.transpose(-1, -2).contiguous()

    def _local_attention(self, q, k, v, pos, mask, previous):
        length = q.shape[1]
        q = q.transpose(1, 2).float().unflatten(1, (self.num_kv_heads, self.kv_groups))
        k, v = (tensor.transpose(1, 2).float() for tensor in (k, v))
        window, sink = self.sliding_window_size, self.attention_sink_size
        if previous is not None:
            # A sink still in the old window has a single copy in the attention.
            old_sink = previous.sink_pos.masked_fill(
                previous.sink_pos >= previous.row_pos[:, None] - window, -1,
            )
        key_pos = pos if mask is None else pos.masked_fill(~mask, -1)
        indices = torch.arange(length, device=q.device)
        chunks = []
        normalizers = []
        size = min(256, window)
        with torch.autocast(device_type=q.device.type, enabled=False):
            for start in range(0, length, size):
                end = min(start + size, length)
                begin = max(0, start - window + 1)
                early = slice(0, min(sink, begin))
                recent = slice(begin, end)
                keys = [k[:, :, early], k[:, :, recent]]
                values = [v[:, :, early], v[:, :, recent]]
                positions = [key_pos[:, early], key_pos[:, recent]]
                order = [indices[early], indices[recent]]
                if previous is not None:
                    keys.extend((previous.sink_k.float(), previous.win_k.float()))
                    values.extend((previous.sink_v.float(), previous.win_v.float()))
                    positions.extend((old_sink, previous.win_pos))
                    order.append(indices.new_full((sink + window,), -1))
                positions = torch.cat(positions, dim=1)[:, None, :]
                delta = pos[:, start:end, None] - positions
                valid = (positions >= 0) & (delta >= 0) & ((delta < window) | (positions < sink))
                valid = valid & (indices[start:end, None] >= torch.cat(order))
                score = (
                    q[:, :, :, start:end].flatten(2, 3) @ torch.cat(keys, dim=2).transpose(-1, -2)
                ).unflatten(2, (self.kv_groups, end - start))
                score = (score * self.attn_scaling).masked_fill(~valid[:, None, None], -torch.inf)
                if mask is not None:
                    score = score.masked_fill(~mask[:, None, None, start:end, None], 0)
                if self.recurrent_router_stats is not None or self.dual_recurrent_state:
                    normalizers.append(score.logsumexp(dim=-1))
                chunk = (
                    score.softmax(-1).flatten(2, 3) @ torch.cat(values, dim=2)
                ).unflatten(2, (self.kv_groups, end - start))
                chunks.append(chunk)
        local = torch.cat(chunks, dim=3).flatten(1, 2).transpose(1, 2)
        log_z_l = None
        if normalizers:
            log_z_l = torch.cat(normalizers, dim=3).flatten(1, 2).transpose(1, 2)
            if mask is not None:
                log_z_l = log_z_l.masked_fill(~mask.unsqueeze(-1), 0)
        return local, log_z_l

    def _update_frontend_state_step(self, k, v, previous, controls):
        """O(1) in-place single-token ring and sink update for inference decode."""
        row_pos = previous.row_pos
        rows = torch.arange(len(row_pos), device=k.device)
        k_step = k[:, 0].to(previous.win_k.dtype)
        v_step = v[:, 0].to(previous.win_v.dtype)
        slot = row_pos % self.sliding_window_size
        previous.win_k[rows, :, slot] = k_step
        previous.win_v[rows, :, slot] = v_step
        previous.win_pos[rows, slot] = row_pos
        if self.recurrent_on_eviction:
            w_lr, a_lr, raw_key = controls
            previous.win_w_lr[rows, slot] = w_lr[:, 0]
            previous.win_a_lr[rows, slot] = a_lr[:, 0]
            if raw_key.size(-1):
                previous.win_k_raw[rows, :, slot] = raw_key[:, 0]
        if self.attention_sink_size:
            s_slot = row_pos.clamp(max=self.attention_sink_size - 1)
            in_sink = row_pos < self.attention_sink_size
            mask = in_sink[:, None, None]
            previous.sink_k[rows, :, s_slot] = torch.where(
                mask, k_step, previous.sink_k[rows, :, s_slot],
            )
            previous.sink_v[rows, :, s_slot] = torch.where(
                mask, v_step, previous.sink_v[rows, :, s_slot],
            )
            previous.sink_pos[rows, s_slot] = torch.where(
                in_sink, row_pos, previous.sink_pos[rows, s_slot],
            )

    def _local_attention_step(self, q, state, slot=None):
        """Read the updated ring and optional salient bank in physical slot order."""
        # Accumulate in FP32 without materializing FP32 copies of either bank on CUDA.
        fp32 = self.recurrent_on_eviction or self.dual_recurrent_state
        precise = fp32 and q.is_cuda and state.win_k.dtype == torch.bfloat16
        dtype = torch.float32 if fp32 else state.win_k.dtype
        query = q[:, 0].unflatten(1, (self.num_kv_heads, self.kv_groups))

        def scores(keys):
            if precise:
                return torch.bmm(
                    query.flatten(0, 1), keys.flatten(0, 1).mT, out_dtype=torch.float32,
                ).unflatten(0, query.shape[:2])
            return (query.to(dtype) @ keys.to(dtype).mT).float()

        def read(weights, values):
            if not precise:
                return weights.to(dtype) @ values.to(dtype)
            # Split probabilities into two BF16 rows for a single grouped matmul.
            high = weights.bfloat16()
            pair = torch.cat((high, (weights - high).bfloat16()), dim=-2)
            result = torch.bmm(
                pair.flatten(0, 1), values.flatten(0, 1), out_dtype=torch.float32,
            ).unflatten(0, query.shape[:2])
            hi, lo = result.chunk(2, dim=-2)
            return hi + lo

        s, w = self.attention_sink_size, self.sliding_window_size
        score = scores(state.win_k) * self.attn_scaling
        if slot is not None:
            # Sinks always use their dedicated slots and accrue no window salience.
            valid = state.win_pos >= s
        else:
            valid = (state.win_pos >= 0) & (state.row_pos[:, None] - state.win_pos < w)
        score.masked_fill_(~valid[:, None, None], -torch.inf)
        if s:
            sink = (query.to(dtype) @ state.sink_k.to(dtype).mT).float() * self.attn_scaling
            valid = state.sink_pos >= 0
            if slot is None:
                valid = valid & (state.sink_pos <= state.row_pos[:, None] - w)
            sink.masked_fill_(~valid[:, None, None], -torch.inf)
            score = torch.cat((sink, score), -1)
        if slot is not None:
            # Only local attention received from later queries affects eviction.
            delta = score.softmax(-1)[..., s:].sum(dim=2)
            index = slot[:, None, None].expand(-1, self.num_kv_heads, -1)
            delta.scatter_(2, index, 0.0)
            state.win_sal.scatter_(2, index, 0.0).add_(delta)
            sal = scores(state.sal_k) * self.attn_scaling
            sal.masked_fill_(state.sal_pos[:, :, None] < 0, -torch.inf)
            score = torch.cat((score, sal), -1)
        probs = score.softmax(-1)
        local = read(probs[..., s:s + w], state.win_v)
        if s:
            local = probs[..., :s].to(dtype) @ state.sink_v.to(dtype) + local
        if slot is not None:
            local = local + read(probs[..., s + w:], state.sal_v)
        log_z_l = None
        if slot is not None or self.recurrent_router_stats is not None or self.dual_recurrent_state:
            log_z_l = score.logsumexp(-1).flatten(1, 2).unsqueeze(1)
        return local.float().flatten(1, 2).unsqueeze(1), log_z_l

    def _router_stats(self, log_z_l, pos, raw):
        far_n = (pos - self.recurrent_start + 1).clamp_min(0)
        log_far_n = far_n.float().log1p().unsqueeze(-1).expand_as(log_z_l)
        read = raw.float().reshape(*log_z_l.shape, self.head_size)
        log_read_rms = read.square().mean(dim=-1).add(1e-6).sqrt().log1p()
        return log_far_n, log_read_rms

    def _router_stat_logits(self, log_z_l, log_n, log_rms):
        stats = torch.stack((log_z_l, log_n, log_rms), dim=-1)
        return (stats * self.recurrent_router_stats).sum(dim=-1)

    def _next_frontend_state(self, k, v, row_pos, count, previous, controls, pos_z, salience):
        end = row_pos + count

        def update(slots, old_pos, tensors):
            index = slots - row_pos[:, None]
            write = (index >= 0) & (slots < end[:, None])
            index = index.clamp(0, k.shape[1] - 1)
            values = []
            for current, name in tensors:
                old = 0 if previous is None else getattr(previous, name)
                if current.ndim == 4:
                    gather = index[:, None, :, None].expand(
                        -1, current.size(2), -1, current.size(3),
                    )
                    new = current.transpose(1, 2).gather(2, gather)
                    values.append(torch.where(write[:, None, :, None], new, old))
                else:
                    new = current.gather(1, index[..., None].expand(-1, -1, current.size(2)))
                    values.append(torch.where(write[..., None], new, old))
            return (*values, torch.where(write, slots, old_pos))

        sink = torch.arange(
            self.attention_sink_size if self.sliding_window_size else 0, device=k.device,
        )
        sinks = update(
            sink.expand(len(row_pos), -1), -1 if previous is None else previous.sink_pos,
            ((k, "sink_k"), (v, "sink_v")),
        )
        ring = torch.arange(self.sliding_window_size, device=k.device)
        slots = end[:, None] - 1
        w_lr, a_lr, raw_key = controls
        win_k, win_v, win_w, win_a, win_raw, win_pos = update(
            slots - (slots - ring) % max(1, self.sliding_window_size),
            -1 if previous is None else previous.win_pos,
            ((k, "win_k"), (v, "win_v"), (w_lr, "win_w_lr"), (a_lr, "win_a_lr"),
             (raw_key, "win_k_raw")),
        )
        if pos_z is None:
            pos_z = k.new_empty(len(k), self.num_heads, 0, dtype=torch.float32)
        if salience is None:
            empty = (len(k), self.num_kv_heads, 0)
            score = k.new_empty(empty, dtype=torch.float32)
            kv = k.new_empty(*empty, self.head_size)
            ctrl = k.new_empty(*empty, 0)
            extra = (score, kv, kv, k.new_empty(empty, dtype=torch.long), score, ctrl, ctrl, ctrl)
        else:
            extra = salience.state
        return HybridSwaState(
            end, *sinks, win_k, win_v, win_pos, win_w, win_a, win_raw, pos_z, *extra,
        )

    def forward(self, hidden, v_first=None, *, cache=None, position_ids=None, attention_mask=None):
        batch, length = hidden.shape[:2]
        mask = attention_mask if attention_mask is None else attention_mask.bool()
        training = torch.is_grad_enabled()
        shift = state = previous = None
        if cache is not None:
            cache = cache.for_layer(self.layer_idx)
            previous = cache.swa_states.get(self.layer_idx)
        step_fast = previous is not None and length == 1 and mask is None and not training
        row_pos = (
            previous.row_pos if previous is not None
            else torch.zeros(batch, device=hidden.device, dtype=torch.long)
        )
        pos = row_pos[:, None]
        if not step_fast:
            steps = torch.arange(length, device=hidden.device).expand(batch, -1)
            pos = pos + steps
        order = None
        if mask is not None:
            # Compact valid tokens so shifts, window indices and cache positions agree.
            count = mask.sum(1)
            destination = torch.where(
                mask, mask.cumsum(1) - 1, count[:, None] + (~mask).cumsum(1) - 1,
            )
            order = torch.empty_like(steps).scatter_(1, destination, steps)
            rows = torch.arange(batch, device=hidden.device)[:, None]
            hidden = hidden[rows, order]
            if v_first is not None:
                v_first = v_first[rows, order]
            if position_ids is not None:
                position_ids = position_ids.expand_as(steps).gather(1, order)
            mask = steps < count[:, None]
        if cache is not None:
            shift, state, _ = cache.layer_states(
                self.layer_idx, hidden, training=training,
                materialize=training or not (hidden.is_cuda and hidden.dtype == torch.bfloat16),
            )
        elif position_ids is not None:
            pos = position_ids.expand_as(pos)
        inputs, gate, first, q, k, v, controls, shortcut, salience = self._frontend_inputs(
            hidden, pos, v_first, shift, previous, mask=mask, step_fast=step_fast,
            return_salience=True,
        )
        positive = pos_z = None
        if self.dual_recurrent_state:
            with torch.autocast(device_type=hidden.device.type, enabled=False):
                pi, log_scale = self._positive_query(q)
                if salience is None:
                    phi, native = self._positive_writes(k, v, pos, mask, previous)
                else:
                    inactive = (pos < self.recurrent_start) if mask is None else (
                        (pos < self.recurrent_start) | ~mask
                    )
                    key = salience.key.repeat_interleave(self.kv_groups, 2)
                    native = salience.value.repeat_interleave(self.kv_groups, 2)
                    phi = self._positive_key(key).masked_fill(inactive[..., None, None], 0)
                    native = native.masked_fill(inactive[..., None, None], 0)
            positive = pi, phi, native
        raw, next_state = self._scan(inputs, hidden, state, cache, mask, positive=positive)
        if self.dual_recurrent_state:
            packed = raw.reshape(batch, length, 2 * self.num_heads, self.head_size)
            raw, raw_pos = packed.chunk(2, 2)
            pos_read, log_plus, pos_z = self._positive_read(
                pi, log_scale, phi, raw_pos, previous, step_fast,
            )
        far = _readout_boundary(self, raw, inputs[0], *shortcut).unflatten(
            -1, (self.num_heads, self.head_size),
        )
        if self.sliding_window_size:
            if salience is not None:
                local, log_z_l = salience.local, salience.log_z
            elif step_fast:
                self._update_frontend_state_step(k, v, previous, controls)
                local, log_z_l = self._local_attention_step(q, previous)
            else:
                local_grad = q.requires_grad or k.requires_grad or v.requires_grad
                if previous is not None:
                    local_grad = local_grad or any(tensor.requires_grad for tensor in previous)
                with torch.set_grad_enabled(torch.is_grad_enabled() and local_grad):
                    local, log_z_l = self._local_attention(q, k, v, pos, mask, previous)
            router_logits = self.recurrent_router(hidden.to(self.recurrent_router.weight)).float()
            if log_z_l is not None:
                log_n, log_rms = self._router_stats(log_z_l, pos, raw)
            if self.recurrent_router_stats is not None:
                router_logits = router_logits + self._router_stat_logits(log_z_l, log_n, log_rms)
            alpha = router_logits.sigmoid()
            far_active = (pos >= self.recurrent_start).unsqueeze(-1)
            alpha = (alpha * far_active).unsqueeze(-1)
            baseline = (1 - alpha) * local + alpha * far
            if self.dual_recurrent_state:
                with torch.autocast(device_type=hidden.device.type, enabled=False):
                    log_z_f = self.kernel_state_mass(log_plus, log_z_l, q.float(), log_n, log_rms)
                    candidate, residual = self._positive_route(
                        log_z_f, log_plus, log_z_l, router_logits, local, far, pos_read,
                    )
                far = torch.lerp(baseline, candidate, residual * far_active.unsqueeze(-1))
            else:
                far = baseline
        out = self.o_proj((far.flatten(-2) * gate.float()).to(self.o_proj.weight))
        if cache is not None:
            if mask is None:
                next_shift = hidden[:, -1]
            else:
                last = hidden[rows.squeeze(1), (count - 1).clamp_min(0)]
                next_shift = torch.where(count[:, None] > 0, last, shift)
            cache.update_layer(self.layer_idx, next_shift, next_state, training=training)
            if step_fast:
                # pos aliases row_pos through RoPE, window masking and the far-field gate.
                row_pos.add_(1)
            else:
                cache.swa_states[self.layer_idx] = self._next_frontend_state(
                    k, v, row_pos, length if mask is None else count, previous, controls, pos_z,
                    salience,
                )
        if order is not None:
            out = out.masked_fill(~mask.unsqueeze(-1), 0)[rows, destination]
            first = first.masked_fill(~mask.unsqueeze(-1), 0)[rows, destination]
        return out, first


@torch.no_grad()
def rebalance_rwkv_gauge(attn: GaugeRwkvAttention, target_rms=0.02):
    """Condition each receptance head while preserving GroupNorm and the RKV shortcut."""
    if isinstance(attn, HybridSwaRwkvAttention):
        return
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
    if shift is None:
        previous = F.pad(hidden[:, :-1], (0, 0, 1, 0))
    elif hidden.shape[1] == 1:
        previous = shift[:, None]
    else:
        previous = torch.cat((shift[:, None], hidden[:, :-1]), dim=1)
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


def _readout_boundary(attn, raw, r, k, v):
    shape = (attn.num_heads, attn.head_size)
    raw = _unscale_raw(attn, raw)
    raw = raw.reshape(-1, attn.tmix_hidden_size)
    norm = attn.g_norm
    if norm.weight.dtype == torch.float32 or attn.r_k.dtype == torch.float32:
        normalized = F.group_norm(raw.float(), norm.num_groups, norm.weight.float(),
                                  norm.bias.float(), norm.eps)
    else:
        normalized = norm(raw.to(norm.weight.dtype))
    far = normalized.reshape_as(r).float()
    if isinstance(attn, HybridSwaRwkvAttention):
        if attn.recurrent_readout_rank:
            far = attn._far_readout(far.unflatten(-1, shape), r.unflatten(-1, shape)).flatten(-2)
        if not attn.recurrent_shortcut:
            return far
    shortcut = (r.float() * k.float()).unflatten(-1, shape) * attn.r_k.float()
    shortcut = shortcut.sum(-1, keepdim=True) * v.float().unflatten(-1, shape)
    return far + shortcut.flatten(-2)


def readout(attn, raw, r, k, v, gate):
    features = _readout_boundary(attn, raw, r, k, v) * gate.float()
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


def rwkv_forward(
    attn: RwkvAttention, hidden, v_first=None, *,
    cache=None, position_ids=None, attention_mask=None,
):
    """Dispatch to the pinned FlashRWKV2 path or the PyTorch reference."""
    if isinstance(attn, HybridSwaRwkvAttention):
        return attn(
            hidden, v_first, cache=cache, position_ids=position_ids, attention_mask=attention_mask,
        )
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
        generator = torch.Generator(device="cpu").manual_seed(0)
        for basis in (target.w1, target.a1):
            basis.copy_(torch.randn(
                basis.shape, generator=generator, device="cpu", dtype=torch.float32,
            ) * 0.01)
        if target.layer_idx > 0 and hasattr(target, "v1") and hasattr(target, "v2"):
            # Keep v2 zero so the value residual starts unchanged and can learn on step one.
            generator = torch.Generator(device="cpu").manual_seed(0)
            target.v1.copy_(
                torch.randn(target.v1.shape, generator=generator, device="cpu", dtype=torch.float32)
                * 0.01
            )
        if isinstance(target, HybridSwaRwkvAttention):
            if target.recurrent_agqa_rank:
                target._initialize_far_agqa()
            if target.recurrent_q_rank:
                target._initialize_far_q()
            if target.recurrent_readout_rank:
                target._initialize_far_readout()
            if target.dual_recurrent_state:
                target._initialize_kernel_state()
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
