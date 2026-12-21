"""Small CPU checks independent of the trained checkpoints."""

import hashlib
import io
import json
import math
import sys
from collections import Counter
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import tilelang
import torch
import torch.nn.functional as F
from transformers.models.lfm3.modeling_lfm3 import (
    Lfm3Attention,
    Lfm3Config,
    Lfm3ForCausalLM,
    Lfm3RotaryEmbedding,
)
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from any2rwkv.tmix import base
from any2rwkv.tmix.base import HybridSwaRwkvAttention, HybridSwaState, _HeavyHitterEvictor
from any2rwkv.tmix.micro_dplr import MicroHeadDPLR
from examples.qwen3_5.modeling import (
    Qwen35RWKVCache,
    Qwen35RWKVConfig,
    Qwen35RWKVForCausalLM,
)
from paper.experiments import longbench, micro_eval, sample
from paper.experiments.analyze import (
    clustered_paired_bootstrap,
    evaluate_p0_acceptance,
    evaluate_tiered_acceptance,
    p0_decomposition_metrics,
    p0_token_metrics,
    stratified_paired_bootstrap,
)
from paper.experiments.compact import compact, pack_cache
from paper.experiments.eval_group import decode, prefill
from paper.experiments.group_data import (
    ensure_lfm3_proportional_rope,
    evictions,
    global_attention_layers,
    p0_byte_budget,
    projections,
    retain,
    rotary_embeddings,
)
from paper.experiments.grouped import GroupedState
from paper.experiments.grouped import step as recurrent_step
from paper.experiments.interventions import bucket_means, dense_far, intervene, mixers
from paper.experiments.longbench import score
from paper.experiments.precision import reconstruct
from paper.experiments.realign import independent_positive
from paper.experiments.train_group import calibrate


def test_longbench_answer_scoring():
    assert score("hotpotqa", "The Magna Carta.", "Magna Carta") == 1
    assert score("hotpotqa", "Benjamin Franklin", "Franklin") == pytest.approx(2 / 3)
    assert score("hotpotqa", "", "Franklin") == 0
    assert score("passage_retrieval_en", "15", "Paragraph 15") == 1
    assert score("passage_retrieval_en", "1 or 15", "Paragraph 15") == 0
    assert score("passage_retrieval_en", "15", "Paragraph 1") == 0


@pytest.fixture
def example():
    torch.manual_seed(13)
    cfg = Qwen3_5TextConfig(
        vocab_size=32, hidden_size=256, num_hidden_layers=2, intermediate_size=64,
        max_position_embeddings=128, layer_types=["linear_attention", "full_attention"],
        head_dim=256, num_attention_heads=4, num_key_value_heads=2,
        linear_num_key_heads=2, linear_num_value_heads=2,
        linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4,
        tie_word_embeddings=True, bos_token_id=1, eos_token_id=2, pad_token_id=0,
    )
    student = Qwen35RWKVForCausalLM(Qwen35RWKVConfig(
        cfg, keep_gdn=True, gqa_qk_norm=True, gqa_rope=True, sliding_window_size=16,
        attention_sink_size=4, recurrent_on_eviction=True, heavy_hitter_slots=8,
        dual_recurrent_state=True, recurrent_shortcut=False, recurrent_router_stats=True,
    )).eval().requires_grad_(False)
    layer = mixers(student)[0]
    layer.kernel_state_res_logit.fill_(1)
    for key in ("x_r", "x_k", "x_v", "x_g"):
        getattr(layer, key).zero_()
    return student, layer, torch.randn(1, 96, 256)


@torch.no_grad()
def test_partition_and_dictionary(example):
    student, layer, hidden = example
    idx = torch.arange(hidden.shape[1])
    data = layer._frontend_inputs(hidden, idx[None], None, return_salience=True)
    q, k, v = data[3:6]
    k = k.repeat_interleave(2, 2)
    v = v.repeat_interleave(2, 2)
    positions = idx[layer.recurrent_start:]
    mass, far = dense_far(layer, data, positions)
    combined = torch.lerp(data[-1].local[:, positions], far, mass.unsqueeze(-1))
    full = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True,
    )
    rebuilt = reconstruct(layer, q, data[4], data[5], idx[None])
    torch.testing.assert_close(rebuilt, full.transpose(1, 2), atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(combined, full.transpose(1, 2)[:, positions], atol=1e-5, rtol=1e-4)
    sampled = torch.tensor([28, 49, 80, 95])
    means = bucket_means(layer, data, sampled.tolist())
    slots = data[-1].trace.mask(sampled[None]).repeat_interleave(2, 1)
    for row, pos in enumerate(sampled):
        mask = (idx >= 4) & (idx <= pos - 16) & ~slots[0, :, row]
        phi = layer._positive_key(k)[0].transpose(0, 1) * mask.unsqueeze(-1)
        expected = (phi.mT @ v[0].transpose(0, 1)) / phi.sum(1).unsqueeze(-1)
        torch.testing.assert_close(means[row], expected)
    with intervene(student, "reconstructed", {}):
        rebuilt = layer(hidden)[0]
    torch.testing.assert_close(layer(hidden)[0], rebuilt)


@pytest.mark.parametrize("mode", ["window", "larger"])
@torch.no_grad()
def test_compact_saturated_decode(example, mode):
    student, layer, hidden = example
    budget = dict(slots=20, window=30)
    with intervene(student, mode, budget):
        reference = layer(hidden)[0]
    with compact(student, mode, budget):
        cache = Qwen35RWKVCache(student.config)
        outputs = [layer(hidden[:, :47], cache=cache)[0]]
        for i in range(47, hidden.size(1)):
            outputs.append(layer(hidden[:, i:i + 1], cache=cache)[0])
    torch.testing.assert_close(torch.cat(outputs, dim=1), reference, rtol=5e-4, atol=2e-5)


def test_independent_positive_excludes_signed_path(example):
    student, layer, hidden = example
    layer.kernel_state_mass.bias.requires_grad_(True)
    layer.recurrent_router.weight.requires_grad_(True)
    with independent_positive(student):
        out = layer(hidden)[0]
        out.square().mean().backward()
        assert layer.kernel_state_mass.bias.grad.abs().sum() > 0
        assert layer.recurrent_router.weight.grad.count_nonzero() == 0
        with torch.no_grad():
            layer.recurrent_router.weight.normal_()
            layer.w0.fill_(20)
            layer.g_norm.bias.fill_(5)
            torch.testing.assert_close(layer(hidden)[0], out, atol=0, rtol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("window", [1, 19, 163])
@torch.no_grad()
def test_chunk_window_totals_and_trace(device, window):
    """Compare every carried score and trace entry to the original lag-ordered sum."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(317)
    b, h, g, d, n, m, sinks = 2, 2, 2, 8, 257, 13, 3
    q = torch.randn(b, n, h * g, d, device=device)
    k, v = torch.randn(2, b, h, m + window + n, d, device=device)
    start = torch.tensor([window + 31, window + 17], device=device)
    pos = start[:, None] + torch.arange(n, device=device)
    ring = start[:, None] + torch.arange(-window, n, device=device)
    order = (ring[:, None, :window] % window).expand(-1, h, -1)
    mask = torch.arange(n, device=device) < torch.tensor([[n], [211]], device=device)
    old = torch.zeros(b, h, m, device=device)
    old[..., 1::2] = -1  # First-min ties between empty slots, then strict zero-score ties.
    prev = HybridSwaState(*([q] * len(HybridSwaState._fields)))._replace(
        sink_k=k[:, :, :sinks], sink_v=v[:, :, :sinks], sal_score=old,
        win_sal=torch.rand(b, h, window, device=device) * (window > 1),
    )
    evict = Mock(wraps=_HeavyHitterEvictor())
    geom = SimpleNamespace(num_kv_heads=h, kv_groups=g, attention_sink_size=sinks,
                           heavy_hitter_slots=m, sliding_window_size=window,
                           attn_scaling=d**-0.5, heavy_hitter_evictor=evict)
    _, _, trace = HybridSwaRwkvAttention._salience_attention(
        geom, q, k, v, pos, mask, prev, order, ring,
    )
    totals = evict.call_args.args[0]
    delta = q.new_empty(b, h, n, window)
    for i in range(0, n, 128):
        size = min(128, n - i)
        rows = q[:, i:i + size].unflatten(2, (h, g)).transpose(1, 2).flatten(2, 3)
        keys = torch.cat((prev.sink_k, k[:, :, m + i:m + i + window + size]), 2)
        logits = (rows @ keys.mT).unflatten(2, (size, g)) * geom.attn_scaling
        col = torch.arange(size, device=device)[:, None]
        lag = col - torch.arange(-window, size, device=device)
        invalid = F.pad((lag < 0) | (lag >= window), (sinks, 0))
        prob = logits.masked_fill(invalid[:, None], -torch.inf).softmax(-1).sum(3)
        idx = col + torch.arange(sinks + 1, sinks + window + 1, device=device)
        delta[:, :, i:i + size] = prob.gather(-1, idx.expand(b, h, -1, -1))
    delta.masked_fill_(~mask[:, None, :, None], 0)
    expected = torch.zeros_like(totals)
    expected[..., :window] = prev.win_sal.gather(2, order)
    for j in range(window - 2, -1, -1):
        expected[..., j + 1:j + 1 + n] += delta[..., j]
    torch.testing.assert_close(totals, expected, rtol=0, atol=0)
    ref = _HeavyHitterEvictor()(expected.cpu(), SimpleNamespace(sal_score=old.cpu()),
                                pos.cpu(), mask.cpu(), window, sinks, m)
    for actual, target in zip(trace, ref, strict=True):
        torch.testing.assert_close(actual.cpu(), target, rtol=0, atol=0)


def _check_salience_lifetimes(batch, slots, continued, device):
    heads, window, sinks = 2, 19, 4
    length = 137 if continued else window + sinks + slots + 73
    start = torch.arange(batch) * 13 + slots + window + sinks if continued else torch.zeros(
        batch, dtype=torch.long,
    )
    pos = start[:, None] + torch.arange(length)
    valid = torch.arange(length) < length - torch.arange(batch)[:, None] * 31
    # Equal incoming scores fill the bank in slot order, then lose every tie.
    scores = torch.ones(batch, heads, window + length)
    scores[:, 1] = torch.arange(window + length)
    old = None
    if continued:
        old = torch.ones(batch, heads, slots)
        # A single low slot is replaced at every step, including 63 -> 64.
        old[:, 1] = 1000
        old[:, 1, -1] = -1
        scores[:, 0, 1] = torch.nextafter(torch.tensor(1.), torch.tensor(2.))
        scores[:, 0, 63:66] = 2
    ref = _HeavyHitterEvictor()(
        scores, None if old is None else SimpleNamespace(sal_score=old),
        pos, valid, window, sinks, slots,
    )
    trace = base._salience_trace_fast(
        scores.to(device), None if old is None else SimpleNamespace(sal_score=old.to(device)),
        pos.to(device), valid.to(device), window, sinks, slots,
    )
    trace = base._FastSalienceTrace(*(x.cpu() for x in trace))
    assert trace.source.shape == (batch, heads, (length + 63) // 64, slots + 64)
    assert trace.source.dtype == torch.int32
    assert trace.birth.dtype == trace.death.dtype == torch.uint8
    for name in ("writes", "final", "scores", "win_sal"):
        torch.testing.assert_close(getattr(trace, name), getattr(ref, name), rtol=0, atol=0)
    # Compare every source (including old bank and ring) as a multiset per query.
    for c, first in enumerate(range(0, length, 64)):
        size = min(64, length - first)
        u = torch.arange(size)[:, None]
        keep = (trace.birth[:, :, c, None] <= u) & (u < trace.death[:, :, c, None])
        live = trace.source[:, :, c, None].expand_as(keep).masked_fill(~keep, -1)
        expected = ref.candidates[:, :, c, None].expand_as(keep).gather(
            -1, ref.slots[:, :, c, :size],
        )
        assert torch.equal(live.sort().values, F.pad(expected, (0, 64), value=-1).sort().values)
    queries = torch.arange(length)[None]
    assert torch.equal(trace.mask(queries), ref.mask(queries))
    if continued:
        assert torch.equal(trace.birth[0, 1, 0, slots:], torch.arange(64))
        assert torch.equal(trace.death[0, 1, 0, slots:], torch.arange(1, 65))
        assert trace.death[0, 1, 1, -65] == 0


@pytest.mark.parametrize("batch", [1, 2, 4])
@pytest.mark.parametrize("slots", [384, 415])
@pytest.mark.parametrize("continued", [False, True])
def test_salience_lifetimes(batch, slots, continued):
    _check_salience_lifetimes(batch, slots, continued, "cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("slots", [384, 415, 447])
def test_tilelang_eviction_lifetimes(slots):
    for continued in (False, True):
        _check_salience_lifetimes(4, slots, continued, "cuda")


def test_salience_kernels_lower_on_cpu():
    target = tilelang.tvm.target.Target({"kind": "cuda", "arch": "sm_120"})
    with target:
        for width, groups, slots in [(128, 4, 384), (256, 4, 415), (256, 6, 447)]:
            geom = (2, groups, width, 1024)
            scale = width**-0.5
            for fn, args in (
                (base._salience_window_kernel, (*geom, 4, slots, scale)),
                (base._salience_totals_kernel, (*geom, 4, slots, scale)),
                (base._eviction_trace_fast, (2, 1024, slots)),
                (base._salience_merge_kernel, (*geom, slots, scale)),
            ):
                assert tilelang.lower(fn.get_tir(*args), target=target).kernel_source


def _check_fast_salience(width, groups, slots, device):
    torch.manual_seed(824)
    batch, heads, window, sinks = 2, 2, 19, 4
    length = slots + window + sinks + 73
    data = torch.randn(batch, length, heads * (groups + 2), width, dtype=torch.bfloat16)
    q, k, v = data.split((heads * groups, heads, heads), 2)
    mask = torch.ones(batch, length, dtype=torch.bool)
    mask[1, :5] = False
    mask[1, 67:99:2] = False
    mask[1, -9:] = False
    atol = 3e-5 if device == "cuda" else 2e-6
    for cuts in ((0, length), (0, 1, 3, 66, 130, 195, length - 41, length)):
        cache = reference = None
        for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
            slab = [x[:, lo:hi] for x in (q, k, v)]
            valid = mask[:, lo:hi] if len(cuts) > 2 else None
            inputs = [x.to(device) for x in slab]
            ref, z, orig, geom, start = retain(*slab, slots, window, sinks,
                                              cache=reference, mask=valid)
            local, log_z, trace, _, first = retain(
                *inputs, slots, window, sinks, cache=cache, fast=True,
                mask=None if valid is None else valid.to(device),
            )
            assert local.dtype == log_z.dtype == torch.float32
            assert start == first
            assert torch.equal(trace.writes.cpu(), orig.writes)
            assert torch.equal(trace.final.cpu(), orig.final)
            torch.testing.assert_close(local.cpu(), ref, atol=atol, rtol=1e-5)
            torch.testing.assert_close(log_z.cpu(), z, atol=atol, rtol=1e-5)
            opts = dict(window=window, sinks=sinks, return_batched=True)
            actual = evictions(*inputs[1:], trace, start, cache=cache, **opts)
            expected = evictions(*slab[1:], orig, start, cache=reference, **opts)
            for x, y in zip(actual, expected, strict=True):
                assert torch.equal(x.cpu(), y)
            reference = pack_cache(geom, *(x.transpose(1, 2) for x in slab[1:]), orig,
                                   previous=reference)
            cache = pack_cache(geom, *(x.transpose(1, 2) for x in inputs[1:]), trace,
                               previous=cache)
            for x, y in zip(cache[:3], reference[:3], strict=True):
                assert torch.equal(x.cpu(), y)
            torch.testing.assert_close(cache[3].cpu(), reference[3], atol=atol, rtol=1e-5)


@pytest.mark.parametrize("width,groups,slots", [(128, 4, 384), (256, 4, 415), (256, 6, 447)])
def test_fast_salience_merge(width, groups, slots):
    _check_fast_salience(width, groups, slots, "cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("width,groups,slots", [(128, 4, 415), (256, 4, 384), (256, 6, 447)])
def test_tilelang_fast_salience(width, groups, slots):
    _check_fast_salience(width, groups, slots, "cuda")


@pytest.mark.parametrize("window,sinks", [(1024, 4), (1, 0)])
def test_fast_salience_causality(window, sinks):
    torch.manual_seed(659)
    first = window + sinks
    length = first + 384 + 17
    q = torch.randn(1, length, 4, 128)
    k, v = torch.randn(2, 1, length, 1, 128)
    # On its first query in the bank the outgoing key dominates the window by
    # more than the FP32 exponential range. It must be visible immediately.
    q[..., 0] = 0
    k[:, sinks, :, 0] = q[:, first, :, 0] = 128
    args = (q, k, v, 384, window, sinks)
    local, z, trace, _, _ = retain(*args, fast=True)
    ref, log_z, original, _, _ = retain(*args)
    assert torch.equal(trace.writes, original.writes)
    torch.testing.assert_close(local[:, first], v[:, sinks].expand(-1, 4, -1))
    torch.testing.assert_close(local, ref, rtol=1e-5, atol=2e-6)
    torch.testing.assert_close(z, log_z, rtol=1e-5, atol=2e-6)
    for x in (q, k, v):
        x[:, -7:].normal_(std=4)
    changed, z2, later, _, _ = retain(*args, fast=True)
    assert torch.equal(trace.writes[..., :-7], later.writes[..., :-7])
    assert torch.equal(local[:, :-7], changed[:, :-7])
    assert torch.equal(z[:, :-7], z2[:, :-7])


@pytest.mark.parametrize(("slots", "group"), [(384, 4), (417, 4), (2996, 4), (5356, 6)])
@torch.no_grad()
def test_selected_kv_matches_causal_reference(slots, group):
    """Compare production-sized windows with a fresh top-k at each sampled query."""
    torch.manual_seed(217)
    sinks, window, width = 4, 1024, 256
    length = sinks + window + slots + 129
    layer = SimpleNamespace(
        num_kv_heads=1, kv_groups=group, sliding_window_size=window, attention_sink_size=sinks,
        heavy_hitter_slots=slots, attn_scaling=width**-0.5,
        heavy_hitter_evictor=_HeavyHitterEvictor(),
    )
    q = torch.randn(1, length, group, width)
    k, v = torch.randn(length, width), torch.randn(length, width)

    def replay():
        def pad(x):
            return F.pad(x[None, None], (0, 0, window + slots, 0))

        return HybridSwaRwkvAttention._salience_attention(
            layer, q, pad(k), pad(v), torch.arange(length)[None], None, None, None,
            torch.arange(-window, length)[None],
        )

    actual, _, trace = replay()
    checks = torch.tensor([0, 3, 1027, 1028, length - 130, length - 129, length - 128,
                           length - 117, length - 65, length - 64, length - 2, length - 1])
    selected = trace.mask(checks[None])[0, 0]
    score = torch.zeros(length)
    first = 0
    for j, t in enumerate(checks.tolist()):
        for lo in range(first, t + 1, 96):
            end = min(lo + 96, t + 1)
            cols = torch.cat((torch.arange(min(sinks, end)),
                              torch.arange(min(end, max(sinks, lo + 1 - window)), end)))
            rows = torch.arange(lo, end)[:, None]
            mask = (cols <= rows) & ((cols < sinks) | (cols > rows - window))
            logits = (q[0, lo:end] @ k[cols].T) * width**-0.5
            p = logits.masked_fill(~mask[:, None], -torch.inf).softmax(-1).sum(1)
            score[cols] += p.masked_fill(cols == rows, 0).sum(0)
        first = t + 1
        count = max(0, t - window - sinks + 1)
        old = torch.topk(score[sinks:sinks + count], min(count, slots)).indices + sinks
        torch.testing.assert_close(selected[j].nonzero().flatten(), old.sort().values)
        recent = torch.arange(min(t + 1, max(sinks, t + 1 - window)), t + 1)
        kept = torch.cat((torch.arange(min(t + 1, sinks)), old, recent))
        assert kept.numel() == kept.unique().numel() == min(t + 1, sinks + window + slots)
        expected = ((q[0, t] @ k[kept].T) * width**-0.5).softmax(-1) @ v[kept]
        torch.testing.assert_close(expected, actual[0, t], rtol=3e-4, atol=2e-5)

    for tensor in (q[0], k, v):
        tensor[-81:] = torch.randn_like(tensor[-81:]) * 10
    changed, _, _ = replay()
    torch.testing.assert_close(actual[:, :-81], changed[:, :-81], rtol=0, atol=0)


@pytest.mark.parametrize("erase", [True, False])
def test_grouped_chunks_and_online_rounding(erase):
    torch.manual_seed(35)
    net = GroupedState(groups=2, heads=4, width=16, rank=8, erase=erase)
    case = dict(key=torch.randn(2, 93, 16), value=torch.randn(2, 93, 16),
                query=torch.randn(11, 4, 16), logz=torch.randn(11, 4), mass=torch.rand(11, 4))
    net.initialize_mass([case], 8)
    chunks, logits = net(case, 8)
    raw, _ = net.sequential(case["key"], case["value"], case["query"], dtype=torch.float32,
                            stride=8)
    torch.testing.assert_close(chunks, raw, atol=1e-6, rtol=1e-5)
    (chunks.square().mean() + logits.square().mean()).backward()
    assert all(p.grad.isfinite().all() and p.grad.abs().sum() > 0 for p in net.parameters())

    with torch.no_grad():
        net.control.normal_(0, 0.05)
        q = torch.randn(1, 96, 4, 16, dtype=torch.bfloat16)
        k, v = torch.randn(2, 1, 96, 2, 16, dtype=torch.bfloat16)
        options = dict(slots=8, window=16, sinks=4)
        reference, final, _ = prefill(q, k, v, net, **options)
        begin, cache, layer = prefill(q[:, :47], k[:, :47], v[:, :47], net, **options)
        size = sum(x.untyped_storage().nbytes() for x in cache)
        assert size == 8 + 28 * 2 * 16 * 4 + 24 * 2 * 4 + 2 * 8 * 16 * 2
        pieces = [begin]
        for i in range(47, q.size(1)):
            at = slice(i, i + 1)
            out, cache = decode(layer, q[:, at], k[:, at], v[:, at], cache, net)
            pieces.append(out)
        torch.testing.assert_close(torch.cat(pieces, 1), reference, atol=2e-5, rtol=1e-4)
        torch.testing.assert_close(cache[-1], final[-1], atol=0, rtol=0)
        assert sum(x.untyped_storage().nbytes() for x in cache) == size


def test_grouped_calibration_uses_bf16_state():
    torch.manual_seed(87)
    net = GroupedState()
    case = dict(key=torch.randn(2, 195, 256), value=torch.randn(2, 195, 256),
                query=torch.randn(3, 8, 256), logz=torch.randn(3, 8),
                mass=torch.rand(3, 8), gate=torch.rand(3, 8, 256),
                local=torch.randn(3, 8, 256), far=torch.randn(3, 8, 256))
    original, final = calibrate(net, [case], torch.randn(128, 2048))
    assert 0 < final < original
    assert torch.all((net.gain >= 0) & (net.gain <= 1))


@pytest.mark.parametrize("erase", [True, False])
def test_grouped_parallel_read_and_gradients(erase):
    torch.manual_seed(327)
    net = GroupedState(groups=2, heads=4, width=16, rank=8, erase=erase)
    key, value = torch.randn(2, 2, 37, 16, requires_grad=True)
    query = torch.randn(37, 4, 16, requires_grad=True)
    params = [key, value, query, net.query, net.key, net.control, net.initial]
    actual = net.parallel(key, value, query, chunk=8)
    state = torch.zeros(2, 8, 16)
    u, beta, decay = net.writes(key)
    reads = net.reads(query)
    out = []
    for i in range(len(query)):
        state = recurrent_step(state, u[:, i], value[:, i], beta[:, i], decay[:, i], erase)
        out.append(reads[:, i] @ state)
    expected = torch.stack(out).flatten(1, 2)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    probe = torch.randn_like(actual)
    first = torch.autograd.grad(actual, params, probe)
    second = torch.autograd.grad(expected, params, probe)
    for a, b in zip(first, second, strict=True):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-4)


def test_p0_geometry_and_proportional_rope():
    qwen = Qwen3_5TextConfig(num_hidden_layers=24, head_dim=256, num_key_value_heads=2)
    lfm = Lfm3Config()
    for cfg, indices, blocks, slot, spare in (
        (qwen, [3, 7, 11, 15, 19, 23], 4, 2056, 1800),
        (lfm, [2, 6, 10, 14, 18, 22], 2, 2064, 1552),
    ):
        assert global_attention_layers(SimpleNamespace(config=cfg)) == indices
        assert p0_byte_budget(cfg) == dict(blocks=blocks, state_bytes=65536, slot_bytes=slot,
                                            extra_slots=31, spare_bytes=spare)

    lfm.rope_parameters["full_attention"]["rope_type"] = "default"
    rotary = Lfm3RotaryEmbedding(lfm)
    model = SimpleNamespace(config=lfm, model=SimpleNamespace(rotary_emb=rotary))
    assert rotary.full_attention_inv_freq.count_nonzero() == 64
    sliding = rotary.sliding_attention_inv_freq.clone()
    params = lfm.rope_parameters["sliding_attention"].copy()
    with pytest.raises(ValueError, match="proportional"):
        ensure_lfm3_proportional_rope(model)
    ensure_lfm3_proportional_rope(model, fix=True)
    assert ensure_lfm3_proportional_rope(model)["nonzero"] == 32
    assert rotary.full_attention_inv_freq[32:].count_nonzero() == 0
    assert lfm.rope_parameters["sliding_attention"] == params
    torch.testing.assert_close(sliding, rotary.sliding_attention_inv_freq)


@pytest.mark.parametrize("arm", ["kda384", "rwkv384", "zero_read_384", "scale415_fit"])
@torch.no_grad()
def test_lfm3_compact_prefix_eviction_and_decode(arm, monkeypatch):
    torch.manual_seed(29)
    cfg = Lfm3Config(hidden_size=32, head_dim=16, num_attention_heads=2, num_key_value_heads=1,
                     num_hidden_layers=1, layer_types=["full_attention"],
                     use_attention_gate=arm != "scale415_fit")
    cfg._attn_implementation = "eager"
    layer = Lfm3Attention(cfg, 0)
    model = SimpleNamespace(config=cfg, model=SimpleNamespace(rotary_emb=Lfm3RotaryEmbedding(cfg)))
    x = torch.randn(1, 41, 32)
    pos = torch.arange(x.size(1))[None]
    rotary = rotary_embeddings(model, x, pos)
    q, k, v, gate = projections(layer, x, rotary)
    assert gate.shape == (1, 41, 2, 1)
    slots, window = 6, 12
    monkeypatch.setattr(longbench, "WINDOW", window)
    local, logz, trace, _, start = retain(q, k, v, slots, window)
    mask = torch.full((41, 41), -torch.inf).triu(1)
    dense = layer(x, rotary, mask)[0]
    prefix = layer.o_proj((local * gate).flatten(2))
    torch.testing.assert_close(dense[:, :start], prefix[:, :start])

    spec = micro_eval.P0DeploymentSpec.for_arm("lfm3", arm, decoupled_gate=arm == "rwkv384")
    net = MicroHeadDPLR(groups=1, heads=2, width=16, blocks=2, rank=8, mode=spec.mode,
                        decoupled_gate=spec.decoupled_gate)
    net.ratio.normal_(0, 0.1)
    net.rel_w.normal_(0, 0.1)
    if arm == "rwkv384":
        net.beta_ratio.normal_(0, 0.1)
    key, val = micro_eval.evictions(k, v, trace, start)
    tail = micro_eval.p0_tail(net, spec, key, val, q[0, start:], logz[0, start:], local[0, start:])
    expected = layer.o_proj((torch.cat((local[:, :start], tail[None]), 1) * gate).flatten(2))
    states = {}

    def forward(lo, hi):
        return longbench.compact_blockwise_forward(
            layer, net, slots, spec.cap, states, spec=spec, hidden_states=x[:, lo:hi],
            position_embeddings=tuple(t[:, lo:hi] for t in rotary),
        )[0]

    split = start - 1 if arm == "kda384" else 36
    actual = torch.cat([forward(0, split)] + [forward(t, t + 1) for t in range(split, 41)], 1)
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)
    if arm == "scale415_fit":
        assert "state" not in states[0]
    else:
        assert states[0]["state"].dtype == torch.float16


@torch.no_grad()
def test_p0_zero_read_keeps_real_gate_and_effective_counts():
    torch.manual_seed(91)
    net = MicroHeadDPLR(groups=1, heads=2, width=64, blocks=1)
    net.rel_w[..., 8] = 2  # Make shrinkage depend on the read norm.
    key, value = torch.randn(2, 1, 5, 64)
    query, local = torch.randn(2, 5, 2, 64)
    logz = torch.randn(5, 2)
    spec = micro_eval.P0DeploymentSpec.for_arm("qwen", "zero_read_384", count_mode="neff_eta")
    assert not spec.local_only and spec.readout_mode == "zero_read"
    micro_eval.require_frozen_deployment(spec, "32k_24")
    with pytest.raises(ValueError, match="Invalid deployment"):
        micro_eval.require_frozen_deployment(replace(spec, readout_mode="learned"), "32k_24")

    read, state, counts = net.sequential_reads(key, value, query, count_mode=spec.count_mode)
    gate = net.effective_gates(query, logz, counts, read, local.unsqueeze(2))
    cache = {}
    out = micro_eval.p0_tail(net, spec, key, value, query, logz, local, cache=cache)
    torch.testing.assert_close(out, (1 - gate) * local)
    torch.testing.assert_close(cache["state"], state)
    torch.testing.assert_close(cache["count"], counts[-1:])
    for arm in ("scale415_fit", "scale415_transfer"):
        scale = micro_eval.P0DeploymentSpec.for_arm("qwen", arm)
        assert scale.local_only
        cache = {}
        scaled = micro_eval.p0_tail(net, scale, None, None, query, logz, local, cache=cache)
        assert "state" not in cache and not torch.allclose(out, scaled)
        torch.testing.assert_close(scaled, local * (0.5 if arm == "scale415_fit" else 0.8))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("slots,count_mode", [(384, "raw"), (415, "neff_unit_groupmean")])
@torch.no_grad()
def test_left_padded_compact_decode(device, slots, count_mode, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(65)
    start = 4 + 1024 + slots
    split = start + 4
    pads = [0, 1, 4, 5]
    x = torch.randn(4, split + 5, 4, 64, device=device)
    layer = SimpleNamespace(layer_idx=0, o_proj=torch.nn.Identity())
    spec = micro_eval.P0DeploymentSpec.for_arm(
        "lfm3", "rwkv384", base_slots=slots, count_mode=count_mode, cap=3,
    )
    net = MicroHeadDPLR(1, 2, 64, 2, 64).to(device)
    net.ratio.normal_(0, 0.05)
    net.ratio[:, -2].fill_(0.25)
    net.rel_w.normal_(0, 0.1)
    net.d_bias.normal_()
    net.w_bias.normal_()

    # Supply identical projected tokens for all splits and both batch shapes.
    def projected(layer, hidden, rotary):
        q, k, v = hidden.split((2, 1, 1), 2)
        return q, k, v, torch.ones_like(q[..., :1])

    monkeypatch.setattr(longbench, "projections", projected)

    def forward(states, inputs, offset, padding, cache):
        pos = torch.arange(offset, offset + inputs.size(1), device=device)
        check_sync = inputs.is_cuda and inputs.size(1) == 1
        if check_sync:
            previous = torch.cuda.get_sync_debug_mode()
            torch.cuda.set_sync_debug_mode("error")
        try:
            return longbench.compact_blockwise_forward(
                layer, net, slots, spec.cap, states, spec=spec, hidden_states=inputs,
                position_embeddings=None, cache=cache, cache_position=pos,
                position_ids=(pos - padding[:, None]).clamp_min(0),
            )[0]
        finally:
            if check_sync:
                torch.cuda.set_sync_debug_mode(previous)

    states, cache = {}, object()
    pad = torch.tensor(pads, device=device)
    prompt = forward(states, x[:, :split], 0, pad, cache)
    crossing = forward(states, x[:, split:split + 1], split, pad, cache)
    st = states[0]["batch"]
    assert "streams" not in st
    assert st["cache"][0].tolist() == [split + 1 - p for p in pads]
    with (
        patch.object(longbench, "compact_step", wraps=longbench.compact_step) as step,
        patch.object(net, "sequential_reads", wraps=net.sequential_reads) as scan,
        patch.object(net, "blend_reads", wraps=net.blend_reads) as blend,
        patch.object(torch.Tensor, "item", side_effect=AssertionError("decode sync")),
    ):
        decoded = forward(states, x[:, split + 1:split + 2], split + 1, pad, cache)
        step.assert_called_once()
        scan.assert_called_once()
        blend.assert_called_once()
        assert scan.call_args.args[0].shape == (4, 1, 1, 64)
    with patch.object(longbench, "compact_step", side_effect=AssertionError("serial prefill")):
        tail = forward(states, x[:, split + 2:], split + 2, pad, cache)
    actual = torch.cat((prompt, crossing, decoded, tail), 1)
    for i, p in enumerate(pads):
        row, row_states, row_cache = x[i:i + 1, p:], {}, object()
        whole_states = {}
        whole = forward(whole_states, row, 0, pad[:1], row_cache)
        cut = split - p
        parts = [forward(row_states, row[:, :cut], 0, pad[:1], row_cache)]
        for t in range(cut, row.size(1)):
            parts.append(forward(row_states, row[:, t:t + 1], t, pad[:1], row_cache))
        torch.testing.assert_close(actual[i:i + 1, p:], whole, rtol=2e-4, atol=2e-5)
        tol = dict(rtol=1e-5, atol=1e-6) if device == "cuda" else dict(rtol=0, atol=0)
        torch.testing.assert_close(actual[i:i + 1, p:], torch.cat(parts, 1), **tol)
        for bank, single in zip(st["cache"], row_states[0]["cache"], strict=True):
            torch.testing.assert_close(bank[i:i + 1], single, **tol)
        for ref in (row_states[0], whole_states[0]):
            torch.testing.assert_close(st["state"][i], ref["state"], **tol)
            torch.testing.assert_close(st["count"][i], ref["count"][0], **tol)


@pytest.mark.parametrize("length", [63, 64, 65, 1024, 1411, 1412, 1413, 1443, 2048])
@torch.no_grad()
def test_compact_prefill_boundaries(length):
    torch.manual_seed(263)
    q, k, v = torch.randn(3, 4, length, 1, 8)
    pad = torch.tensor([1, 0, 4, 37])
    mask = torch.arange(length) >= pad[:, None]
    for batch, valid in ((2, None), (4, None), (1, mask[:1]), (2, mask[:2]), (4, mask)):
        local, logz, trace, geom, start = retain(q[:batch], k[:batch], v[:batch], mask=valid)
        packed = pack_cache(geom, k[:batch].transpose(1, 2), v[:batch].transpose(1, 2), trace,
                            lengths=None if valid is None else valid.sum(1))
        key, value, writes = evictions(k[:batch], v[:batch], trace, start, return_batched=True)
        selected = trace.mask(torch.tensor([[length - 1]]))
        for i in range(batch):
            p = 0 if valid is None else pad[i].item()
            inputs = [x[i:i + 1, p:] for x in (q, k, v)]
            ref, z, single, layer, first = retain(*inputs)
            expected = pack_cache(layer, *(x.transpose(1, 2) for x in inputs[1:]), single)
            torch.testing.assert_close(local[i:i + 1, p:], ref, rtol=0, atol=0)
            torch.testing.assert_close(logz[i:i + 1, p:], z, rtol=0, atol=0)
            assert torch.equal(selected[i:i + 1, ..., p:],
                               single.mask(torch.tensor([[length - p - 1]])))
            assert not local[i, :p].any() and not logz[i, :p].any()
            for bank, target in zip(packed, expected, strict=True):
                torch.testing.assert_close(bank[i:i + 1], target, rtol=0, atol=0)
            assert torch.equal(writes[i], torch.arange(writes.size(1)) >= p)
            for x, y in zip((key, value), evictions(*inputs[1:], single, first), strict=True):
                torch.testing.assert_close(x[i, :, writes[i]], y, rtol=0, atol=0)


@torch.no_grad()
def test_compact_matches_chronological_reference():
    torch.manual_seed(723)
    length, slots, window, sinks = 295, 17, 64, 4
    q = torch.randn(1, length, 4, 16)
    k, v = torch.randn(2, 1, length, 2, 16)
    local, logz, trace, layer, start = retain(q, k, v, slots, window, sinks)
    history = [F.pad(x.transpose(1, 2), (0, 0, slots + window, 0)) for x in (k, v)]
    ref, z, original = HybridSwaRwkvAttention._salience_attention(
        layer, q, *history, torch.arange(length)[None], None, None, None,
        torch.arange(-window, length)[None],
    )
    torch.testing.assert_close(local, ref, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(logz, z, atol=1e-6, rtol=1e-5)
    assert torch.equal(trace.final, original.final)
    assert torch.equal(trace.writes, original.writes)
    index = original.writes[0, :, start:] - slots - window
    for x, result in zip((k, v), evictions(k, v, trace, start), strict=True):
        assert torch.equal(result, x[0, index, torch.arange(2)[:, None]])


@pytest.mark.parametrize("slots,chunk", [(384, 256), (415, 512), (384, 1024), (415, 1500),
                                          (384, 257)])
@torch.no_grad()
def test_chunked_compact_history(slots, chunk):
    """Slabs can start before saturation, during a partial bank, or after wraparound."""
    torch.manual_seed(631)
    length = 2048
    q, k, v = torch.randn(3, 2, length, 1, 8)
    pad = torch.tensor([0, 579])
    mask = torch.arange(length) >= pad[:, None]
    cache = None
    parts, norms, keys, values, valid = [], [], [], [], []
    for lo in range(0, length, chunk):
        slab = slice(lo, lo + chunk)
        inputs = [x[:, slab] for x in (q, k, v)]
        local, logz, trace, geom, start = retain(*inputs, slots, cache=cache, mask=mask[:, slab])
        key, value, writes = evictions(*inputs[1:], trace, start, cache=cache, return_batched=True)
        cache = pack_cache(geom, *(x.transpose(1, 2) for x in inputs[1:]), trace, previous=cache,
                           lengths=mask[:, slab].sum(1))
        parts.append(local)
        norms.append(logz)
        keys.append(key)
        values.append(value)
        valid.append(writes)
    for i, p in enumerate(pad.tolist()):
        inputs = [x[i:i + 1, p:] for x in (q, k, v)]
        ref, z, trace, geom, start = retain(*inputs, slots)
        expected = pack_cache(geom, *(x.transpose(1, 2) for x in inputs[1:]), trace)
        torch.testing.assert_close(torch.cat(parts, 1)[i:i + 1, p:], ref, rtol=0, atol=0)
        torch.testing.assert_close(torch.cat(norms, 1)[i:i + 1, p:], z, rtol=0, atol=0)
        for actual, target in zip(cache, expected, strict=True):
            torch.testing.assert_close(actual[i:i + 1], target, rtol=0, atol=0)
        keep = torch.cat(valid, 1)[i]
        expected = evictions(*inputs[1:], trace, start)
        for stream, target in zip((keys, values), expected, strict=True):
            torch.testing.assert_close(torch.cat(stream, 2)[i, :, keep], target, rtol=0, atol=0)


@torch.no_grad()
def test_masked_compact_slabs():
    torch.manual_seed(233)
    q = torch.randn(2, 71, 4, 16)
    k, v = torch.randn(2, 2, 71, 2, 16)
    mask = torch.rand(2, 71) > 0.25
    mask[0, :2] = False
    mask[1, 41:53] = False
    cache, parts, cuts = None, [], (0, 2, 5, 41, 53, 71)
    for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
        inputs = [x[:, lo:hi] for x in (q, k, v)]
        valid = mask[:, lo:hi]
        local, _, trace, geom, start = retain(*inputs, 5, 9, 3, cache=cache, mask=valid)
        key, value, writes = evictions(*inputs[1:], trace, start, cache=cache, slots=5,
                                       window=9, sinks=3, return_batched=True)
        assert not local[~valid].any()
        assert not key.transpose(1, 2)[~writes].any()
        assert not value.transpose(1, 2)[~writes].any()
        before = cache
        cache = pack_cache(geom, *(x.transpose(1, 2) for x in inputs[1:]), trace,
                           previous=before, lengths=valid.sum(1))
        if lo == 41:
            for old, new in zip(before, cache, strict=True):
                assert torch.equal(old[1], new[1])
        parts.append(local)
    for i, keep in enumerate(mask):
        inputs = [x[i:i + 1, keep] for x in (q, k, v)]
        ref, _, trace, geom, _ = retain(*inputs, 5, 9, 3)
        expected = pack_cache(geom, *(x.transpose(1, 2) for x in inputs[1:]), trace)
        torch.testing.assert_close(torch.cat(parts, 1)[i, keep], ref[0], rtol=0, atol=0)
        for actual, target in zip(cache, expected, strict=True):
            torch.testing.assert_close(actual[i], target[0], rtol=0, atol=0)


@pytest.mark.parametrize("arm,mode,count_mode,decoupled", [
    ("kv415", None, "raw", False),
    ("rwkv384", "ortho_dplr", "raw", False),
    ("rwkv384", "ortho_dplr", "neff_unit_groupmean", True),
    ("rwkv384", "dir_dplr", "raw", True),
    ("rwkv384", "dir_dplr", "neff_eta", False),
])
@torch.no_grad()
def test_compact_chunked_decode(arm, mode, count_mode, decoupled, monkeypatch):
    torch.manual_seed(90)
    monkeypatch.setattr(longbench, "WINDOW", 16)
    spec = micro_eval.P0DeploymentSpec.for_arm(
        "qwen", arm, mode=mode or "ortho_dplr", count_mode=count_mode,
        decoupled_gate=decoupled, cap=3,
    )
    net = None
    if mode:
        net = MicroHeadDPLR(1, 2, 16, 2, 8, mode, decoupled_gate=decoupled)
        net.d_bias.normal_()
        net.ratio.normal_(0, 0.1)
        net.rel_w.normal_(0, 0.1)
        if decoupled:
            net.beta_ratio.normal_(0, 0.1)
    start = 4 + 16 + spec.slots
    length = start + 43
    pad = [0, 42, 43, 45]
    mask = torch.arange(length) >= torch.tensor(pad)[:, None]
    tokens = torch.randn(4, length + 4, 4, 16)

    def run(st, x, valid=None):
        return longbench._compact_stream(net, spec.slots, spec.cap, spec, st,
                                         *x.split((2, 1, 1), dim=2), mask=valid)

    state, pieces = {}, []
    cuts = (0, 2, 31, start - 1, start + 17, length)
    for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
        pieces.append(run(state, tokens[:, lo:hi], mask[:, lo:hi]))
    refs = [{} for _ in pad]
    actual = torch.cat(pieces, 1)
    for i, p in enumerate(pad):
        ref = run(refs[i], tokens[i:i + 1, p:length])
        torch.testing.assert_close(actual[i:i + 1, p:], ref, atol=0, rtol=0)
    for t in range(length, length + 5):
        if t > length:
            actual = run(state, tokens[:, t - 1:t])
        for i, row in enumerate(refs):
            if t > length:
                ref = run(row, tokens[i:i + 1, t - 1:t])
                torch.testing.assert_close(actual[i:i + 1], ref, rtol=0, atol=0)
            for bank, target in zip(state["cache"], row["cache"], strict=True):
                torch.testing.assert_close(bank[i:i + 1], target, rtol=0, atol=0)
            if net is None:
                assert "state" not in state and "count" not in state
            elif "state" in row:
                torch.testing.assert_close(state["state"][i], row["state"], rtol=0, atol=0)
                torch.testing.assert_close(state["count"][i], row["count"][0], rtol=0, atol=0)
            else:
                assert not state["state"][i].any() and not state["count"][i].any()


class _Tokenizer:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        if len(text) == 2 and text.startswith(" "):
            return [ord(text[1])]
        return list(map(ord, text))

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return messages[0]["content"]


def test_chat_text_replays_string_and_dict_arguments_without_mutation():
    calls = [dict(function=dict(name="search", arguments=args))
             for args in ('{"q": "a"}', {"q": "b"})]
    doc = dict(messages=[dict(role="assistant", tool_calls=calls)])
    original = json.dumps(doc)

    def render(messages, *, tokenize, add_generation_prompt):
        assert not tokenize and not add_generation_prompt
        return [call["function"]["arguments"] for call in messages[0]["tool_calls"]]

    tok = SimpleNamespace(apply_chat_template=render)
    for _ in range(2):
        assert sample._chat_text(tok, doc) == [{"q": "a"}, {"q": "b"}]
        assert json.dumps(doc) == original


def test_p0_manifest_and_fingerprints(monkeypatch):
    manifest = sample.P0_NATURAL_MANIFEST
    assert {k: len(v) for k, v in manifest.items()} == {"8k_32": 32, "32k_24": 24, "64k_12": 12}
    assert len({(d["path"], d["row"]) for docs in manifest.values() for d in docs}) == 68
    docs = manifest["64k_12"]
    sources = {r["row"]: r["source"] for r in docs}
    monkeypatch.setattr(sample, "records", lambda path, cols: (
        dict(category=sources.get(i), untruncated_content="a" * (70000 if i == 1895 else 3))
        for i in range(max(sources) + 1)
    ))
    data = sample.build_p0_natural_split(".", _Tokenizer(), "64k_12", verify=False)
    assert [r["length"] for r in data] == [65536] + [3] * 11
    ids = [[0, 1], [258]]
    digests = [hashlib.sha256(bytes(b)).hexdigest() for b in
               ([0, 0, 0, 0, 1, 0, 0, 0], [2, 1, 0, 0])]
    expected = hashlib.sha256("".join(digests).encode()).hexdigest()
    monkeypatch.setitem(sample.P0_FINGERPRINTS["qwen"], "example", expected)
    assert sample.verify_p0_fingerprint("qwen", "example", ids) == expected
    with pytest.raises(ValueError, match="mismatch"):
        sample.verify_p0_fingerprint("qwen", "example", ids[::-1])


def test_scaled_slots_and_natural_128k(tiny_lfm3, monkeypatch):
    qwen = Qwen3_5TextConfig(head_dim=256, num_key_value_heads=4)
    budget = p0_byte_budget(qwen)
    assert budget["state_bytes"] == 131072 and budget["extra_slots"] == 31
    for arm in micro_eval.P0_ARMS:
        spec = micro_eval.P0DeploymentSpec.for_arm("qwen", arm, base_slots=1536)
        assert spec.slots == (1567 if "415" in arm else 1536)
        assert spec.shared_eviction_start == 4 + 1024 + 1567
        for split in ("128k", "vt_32k", "vt_128k", "math500_think"):
            micro_eval.require_frozen_deployment(spec, split)
            with pytest.raises(ValueError, match="Invalid deployment"):
                micro_eval.require_frozen_deployment(replace(spec, slots=spec.slots - 1), split)
    docs = [dict(doc_id=1, domain="paper", source="a", ids=[5, 6]),
            dict(doc_id=2, domain="code", source="b", text="x" * 131073)]
    data = "\n".join(map(json.dumps, docs)) + "\n\n"
    monkeypatch.setattr(Path, "open", lambda *args: io.StringIO(data))
    a, b = sample.load_natural_jsonl("docs.jsonl", _Tokenizer())
    assert a == dict(**docs[0], split="128k", length=2, digest=sample.sequence_digest([5, 6]))
    assert b["length"] == 131072 and b["digest"] == sample.sequence_digest([ord("x")] * 131072)

    short_docs = [dict(doc_id=i, source="a", domain="code", ids=ids)
                  for i, ids in enumerate(([3, 4, 5], [6, 7]))]
    short_data = "\n".join(map(json.dumps, short_docs))
    monkeypatch.setattr(micro_eval, "load_p0_teacher", lambda *args: tiny_lfm3)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda path: _Tokenizer())
    monkeypatch.setattr(Path, "open", lambda *args: io.StringIO(short_data))
    args = SimpleNamespace(teacher="tiny", device="cpu", deployments=[dict(arm="teacher")],
                           p0_splits=["128k"], natural_128k="docs.jsonl", read_diagnostics=False,
                           out=Mock())
    micro_eval.run_p0_evaluation(args)
    report = json.loads(args.out.write_text.call_args.args[0])
    assert report["fingerprints"]["128k"] == sample.dataset_fingerprint(
        d["ids"] for d in short_docs
    )


def test_lm_eval_report_slices(monkeypatch):
    samples = [dict(doc_id=i, arguments=[("abc", {})], resps=[["x" * (length - 3)]],
                    filtered_resps=["answer"], filter="none", math_verify=int(i % 2 == 0))
               for i, length in enumerate((1443, 1444, 2048, 2049, 4096, 4097))]
    samples.append(dict(samples[0], filter="other"))
    result = dict(samples=dict(minerva_math500=samples))
    rows = micro_eval.extract_cot_rows(result, _Tokenizer(), arm="rwkv384", seed=1)
    assert rows[1] == dict(cluster_id=1, arm="rwkv384", seed=1, prompt_tokens=3, gen_tokens=1441,
                           total_tokens=1444, eviction_start=1443, eviction_triggered=True,
                           evicted_tokens=1, correct=False, score=0.0)
    buckets = micro_eval.summarize_cot_buckets(rows)
    assert buckets["all"] == dict(count=6, accuracy=0.5)
    assert buckets["no_eviction"] == dict(count=1, accuracy=1)
    assert buckets["evicted_any"] == dict(count=5, accuracy=0.4)
    assert buckets["evicted_2k"]["count"] == 3 and buckets["evicted_4k"]["count"] == 1
    scaled = micro_eval.summarize_cot_buckets(rows, eviction_start=2595)
    assert scaled["evicted_2k"] == scaled["evicted_any"] == dict(count=2, accuracy=0.5)
    assert scaled["evicted_4k"]["count"] == 1
    source = dict(benchmarks={"MMLU": dict(score=0.8, count=100), "GSM8K": {}})
    converted = dict(benchmarks={"MMLU": dict(score=0.79, count=100)})
    monkeypatch.setattr(Path, "read_text", lambda path: json.dumps(source))
    a, b = micro_eval.import_lm_eval_sanity("source.json", converted, reference_arm="source")
    assert (a["arm"], b["arm"], b["reference_arm"]) == ("source", "rwkv384", "source")
    assert a["score"] == 0.8 and b["score"] == 0.79 and a["count"] == b["count"] == 100
    assert not b["discriminative"] and b["role"] == "short_context_sanity"


def test_lm_eval_bridge(tiny_lfm3, monkeypatch):
    tok = _Tokenizer()
    tok.name_or_path = "test-tokenizer"
    spec = micro_eval.P0DeploymentSpec.for_arm("lfm3", "kv415", base_slots=1536)
    runner = Mock()
    monkeypatch.setitem(sys.modules, "lm_eval.tasks", SimpleNamespace(TaskManager=SimpleNamespace))
    monkeypatch.setattr("any2rwkv.utils.eval.run_lm_eval", runner)
    for split, length in (("vt_32k", 32768), ("vt_128k", 131072)):
        examples = [{"doc_id": i, str(length): v} for i, v in enumerate((-1.0, 0.25))]
        runner.return_value = dict(samples=dict(ruler_vt=examples))
        result = micro_eval.evaluate_p0_lm_eval(tiny_lfm3, tok, spec, split=split, limit=2)
        manager = runner.call_args.kwargs["task_manager"]
        assert manager.metadata == dict(max_seq_lengths=[length], tokenizer="test-tokenizer")
        runner.assert_called_with(tiny_lfm3, tok, tasks=("ruler_vt",), task_manager=manager,
                                  log_samples=True, limit=2, batch_size=1, max_length=length)
        assert result["vt_rows"] == [dict(cluster_id=1, split=split, seq_length=length,
                                          arm=spec.arm, seed=spec.seed, score=0.25, correct=0.25)]
    runner.side_effect = ModuleNotFoundError("No module named 'wonderwords'")
    with pytest.raises(ImportError, match=r"lm-eval\[ruler\]"):
        micro_eval.evaluate_p0_lm_eval(tiny_lfm3, tok, spec, split="vt_32k")
    runner.side_effect = None
    entry = dict(doc_id=1, filter="none", arguments=[("prompt", {})], resps=[["x" * 2048]],
                 math_verify=1)
    runner.return_value = dict(samples=dict(minerva_math500=[entry]))
    result = micro_eval.evaluate_p0_lm_eval(tiny_lfm3, tok, spec, split="math500_think", limit=3)
    runner.assert_called_with(tiny_lfm3, tok, benchmarks=("MATH-500",), apply_chat_template=True,
                              enable_thinking=True, think_end_token="</think>", max_gen_toks=16384,
                              max_length=20480, samples_per_suite=3, batch_size=1)
    assert result["cot_rows"][0]["eviction_start"] == spec.shared_eviction_start
    assert result["cot_rows"][0]["raw_cot_count_captured"] is False
    assert result["buckets"]["no_eviction"]["accuracy"] == 1
    suites = ("MMLU", "MMLU-Pro", "HumanEval", "MBPP")
    runner.return_value = dict(benchmarks={s: dict(score=0.9, count=10) for s in suites})
    result = micro_eval.evaluate_p0_lm_eval(tiny_lfm3, tok, spec, split="sanity",
                                            batch_size=2, confirm_run_unsafe_code=True)
    runner.assert_called_with(tiny_lfm3, tok, benchmarks=suites, apply_chat_template=True,
                              enable_thinking=False, samples_per_suite=0, batch_size=2,
                              confirm_run_unsafe_code=True)
    assert [r["suite"] for r in result["sanity_rows"]] == list(suites)


def test_cot_raw_lengths_survive_hflm_postprocessing(tiny_lfm3, monkeypatch):
    from lm_eval.models.huggingface import HFLM
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast

    vocab = ["<pad>", "Q", "<eos>", "<think>Problem:", "step", "</think>", "42", "Problem:"]
    backend = Tokenizer(WordLevel({word: i for i, word in enumerate(vocab)}))
    backend.pre_tokenizer = WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", eos_token="<eos>")
    # HFLM sorts the longer prompt first. Only the first answer has an EOS.
    long = [3] + [4] * 1440 + [5, 6, 2]
    short = [3, 4, 5, 6]
    generated = torch.tensor([long + [0], short + [0] * (len(long) + 1 - len(short))])
    monkeypatch.setattr(tiny_lfm3, "generate", lambda input_ids, **kw:
                        torch.cat((input_ids, generated), 1))

    def run(model, tokenizer, **kwargs):
        lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=kwargs["batch_size"],
                  max_length=kwargs["max_length"], enable_thinking=kwargs["enable_thinking"],
                  think_end_token=kwargs["think_end_token"])
        requests = [SimpleNamespace(args=(p, {"until": ["Problem:"]})) for p in ("Q", "Q Q")]
        answers = lm.generate_until(requests, disable_tqdm=True)
        assert answers == ["42", "42"]
        return dict(samples=dict(minerva_math500=[
            dict(doc_id=i, arguments=[req.args], resps=[[answers[i]]], filter="none", math_verify=1)
            for i, req in enumerate(requests)
        ]))

    monkeypatch.setattr("any2rwkv.utils.eval.run_lm_eval", run)
    spec = micro_eval.P0DeploymentSpec.for_arm("lfm3", "teacher")
    result = micro_eval.evaluate_p0_lm_eval(tiny_lfm3, tok, spec, split="math500_think",
                                            batch_size=2)
    a, b = result["cot_rows"]
    assert a["raw_cot_count_captured"] is True and b["raw_cot_count_captured"] is True
    assert (a["prompt_tokens"], a["gen_tokens"], a["eviction_triggered"]) == (1, len(short), False)
    assert (b["prompt_tokens"], b["gen_tokens"], b["eviction_triggered"]) == (2, len(long), True)


def test_p0_balanced_swaps():
    items = sample.paired_lookup_prompts(_Tokenizer(), length=2048)
    assert len(items) == 128 and items[-1]["sample"] == 1114
    counts = Counter()
    for a, b in zip(items[::2], items[1::2], strict=True):
        cell = a["depth"], a["label"]
        assert a["cluster_id"] == b["cluster_id"]
        assert (a["variant"], b["variant"]) == ("orig", "swap")
        assert (b["label"] - a["label"]) % 8 == (1 if not counts[cell] else 7)
        assert Counter(a["prompt"]) == Counter(b["prompt"])
        diff = np.flatnonzero(np.not_equal(a["prompt"], b["prompt"]))
        assert len(diff) == 2 and set(diff) == set(a["swapped_positions"])
        for item in (a, b):
            assert item["prompt"][item["swapped_positions"][0]] == item["options"][item["label"]]
        counts[cell] += 1
    assert len(counts) == 32 and set(counts.values()) == {2}


def test_p0_qa_short_answer_and_same_raw_context(monkeypatch):
    docs = [dict(context=c * 8200, input="Who?", answers=["The clerk"]) for c in "aab"]
    text = "\n".join(map(json.dumps, docs))
    monkeypatch.setattr(Path, "open", lambda *args: io.StringIO(text))
    lfm = SimpleNamespace(apply_chat_template=_Tokenizer().apply_chat_template,
                          encode=lambda *a, **kw: [4, 2])
    items = longbench.prepare_p0_qa(_Tokenizer(), ".", lfm3_tok=lfm, verify=False)
    assert len(items) == 4
    for item in items:
        assert item["lfm3_ids"] == [4, 2]
        assert "Give only the short answer" in "".join(map(chr, item["ids"]))
        assert score(item["task"], "clerk!", item["answers"][0]) == 1
    rows = [dict(task=t, mode="kv415", score=i, length=9000, truncated=i == 0)
            for i, t in enumerate(longbench.P0_QA_TASKS) for _ in range(1 + i)]
    summary = longbench.summarize_lb(rows, ["kv415"])
    assert summary["buckets"]["all"]["qa_macro"]["kv415"] == 0.5
    assert summary["truncated"]["kv415"] == 1


def test_p0_locks_costs_and_retention():
    spec = micro_eval.P0DeploymentSpec("qwen", "rwkv384")
    micro_eval.require_frozen_deployment(spec, "32k_24")
    with pytest.raises(FrozenInstanceError):
        spec.slots = 415
    for mutable in (None, {"arm": "rwkv384"}):
        with pytest.raises(ValueError, match="frozen"):
            micro_eval.require_frozen_deployment(mutable, "id_64_pairs")
    for invalid in (replace(spec, base_slots=True, slots=1), replace(spec, cap=True)):
        with pytest.raises(ValueError, match="Invalid deployment"):
            micro_eval.require_frozen_deployment(invalid, "128k")
    for arm in ("scale415_transfer", "scale415_fit"):
        invalid = micro_eval.P0DeploymentSpec.for_arm("qwen", arm, decoupled_gate=True)
        with pytest.raises(ValueError, match="Invalid deployment"):
            micro_eval.require_frozen_deployment(invalid, "32k_24")
    positions = []
    for arm in ("rwkv384", "scale415_fit"):
        spec = micro_eval.P0DeploymentSpec.for_arm("qwen", arm)
        positions.append(micro_eval.shared_alignment_positions(8192, seed=spec.seed, step=6))
    torch.testing.assert_close(*positions)
    p = positions[0]
    for seed, step in ((spec.seed + 1, 6), (spec.seed, 7)):
        assert not torch.equal(p, micro_eval.shared_alignment_positions(8192, seed=seed, step=step))
    assert len(p.unique()) == 512 and p.min() >= 1443 and p.max() < 8192
    cost = micro_eval.P0CostRecord("fit", "mixed", 8192, 512, 1, 256, 1, 1800, 30, 64)
    assert cost.within_30min_budget and not replace(cost, wall_seconds=1801).within_30min_budget
    q = torch.randn(1, 41, 4, 8)
    k, v = torch.randn(2, 1, 41, 2, 8)
    _, _, trace, _, _ = retain(q, k, v, slots=3, window=8)
    selected = trace.mask(torch.tensor([[40]]))[0, :, 0]
    kept = selected[0].nonzero()[0].item()
    lost = next(i for i in range(4, 33) if not selected[:, i].any())
    stats = micro_eval.classify_swapped_positions({2: trace}, 41, (lost, kept))
    assert stats["target_evicted_all_layers"] and stats["retained_any_layer"] == [False, True]
    assert stats["retained_by_layer"][2] == selected[:, [lost, kept]].tolist()


@pytest.mark.parametrize("rank,blocks,extra_slots", [(128, 2, 63), (256, 1, 127)])
def test_p0_rescue_checkpoint_geometry(rank, blocks, extra_slots, monkeypatch):
    cfg = Qwen3_5TextConfig(head_dim=256, num_key_value_heads=1, num_attention_heads=2,
                           num_hidden_layers=1, layer_types=["full_attention"])
    model = SimpleNamespace(config=cfg, device="cpu")
    default = micro_eval.P0DeploymentSpec.for_arm("qwen", "rwkv384")
    assert default.report_fields() == dict(
        model_family="qwen", arm="rwkv384", mode="ortho_dplr", readout_mode="learned",
        count_mode="raw", cap=None, linear_scale=0.4, decoupled_gate=False, count_free=False,
        slots=384, seed=20270104,
    )
    architecture = dict(mode="dir_dplr", rank=rank, ortho_read=True, alpha_local_only=True,
                        decoupled_gate=True, dynamic_gate=False, w_logit_max=0.0,
                        multiscale_decay=True)
    trained = replace(default, **architecture, count_mode="neff_unit", cap=10, seed=20270105)
    summary = dict(spec=trained.report_fields(), costs=[dict(wall_seconds=900, gpu_minutes=15)])
    weights = MicroHeadDPLR(groups=1, heads=2, width=256, blocks=blocks, **architecture)
    monkeypatch.setattr(Path, "exists", lambda path: path.name == "summary.json")
    monkeypatch.setattr(Path, "read_text", lambda path: json.dumps(summary))
    monkeypatch.setattr(micro_eval, "load_file", lambda path: weights.state_dict())
    plan = [dict(arm=arm, checkpoint="fit") for arm in ("rwkv384", "zero_read_384")]
    deployments, costs = micro_eval.load_p0_deployments(model, plan)
    assert costs == [dict(arm="rwkv384", seed=20270105, wall_seconds=900, gpu_minutes=15)]
    zero = replace(trained, arm="zero_read_384", readout_mode="zero_read")
    assert set(deployments) == {trained, zero}
    control = micro_eval.P0DeploymentSpec.for_arm("qwen", "kv415", rank=rank)
    assert control.slots == 384 + extra_slots
    assert control.shared_eviction_start == trained.shared_eviction_start == 1028 + control.slots
    for spec in (trained, zero, control):
        micro_eval.require_frozen_deployment(spec, "32k_24")
    for nets in deployments.values():
        assert nets[0].blocks == blocks
        assert all(getattr(nets[0], key) == value for key, value in architecture.items())
    report = micro_eval.evaluate_p0_natural(model, [], deployments)
    assert report["stability"]["extra_slots"] == extra_slots
    assert report["stability"]["budget_bytes"] == weights.persistent_bytes()
    report.update(costs=costs, deployments=[trained.report_fields(), control.report_fields()])
    assert evaluate_p0_acceptance(report)["stability_and_budget"]["status"] == "pass"
    report["deployments"][1] = micro_eval.P0DeploymentSpec.for_arm("qwen", "kv415").report_fields()
    assert evaluate_p0_acceptance(report)["stability_and_budget"]["status"] == "fail"
    for invalid in (replace(trained, rank=96), replace(control, slots=415),
                    replace(trained, arm="kda384"), replace(default, mode="kda")):
        with pytest.raises(ValueError, match="Invalid deployment"):
            micro_eval.require_frozen_deployment(invalid, "32k_24")
    for field in ("blocks", "extra_slots"):
        summary["spec"] = dict(trained.report_fields(), **{field: 0})
        with pytest.raises(ValueError, match=field):
            micro_eval.load_p0_deployments(model, plan)


def test_p0_segments_and_paired_sampling():
    x = np.arange(9001)
    metrics = p0_token_metrics(x, 2 * x, -x)
    assert metrics["kl"] == 4500 and metrics["nll"] == 8999 and metrics["teacher_nll"] == -4499.5
    for name, lo, hi in (("first_8k", 0, 8192), ("shared_eviction", 1443, 9001),
                         ("first_half", 0, 4500), ("last_half", 4500, 9001)):
        segment = metrics["segments"][name]
        assert segment["kl"] == x[lo:hi].mean()
        assert segment["nll"] == 2 * x[:-1][lo:hi].mean()
    rows = []
    for doc, domain, values in (("a", "math", [1, 3]), ("b", "paper", [3]),
                                ("c", "code", [0]), ("d", "code", [4, 6, 8])):
        rows.append(dict(doc_id=doc, domain=domain, arm="b", kl=2))
        rows.extend(dict(doc_id=doc, domain=domain, arm="a", seed=i, kl=v)
                    for i, v in enumerate(values))
    result = stratified_paired_bootstrap(rows, "a", "b", n_boot=500)
    assert result == stratified_paired_bootstrap(rows, "a", "b", n_boot=500)
    assert result["diff"] == pytest.approx(2 / 3)
    assert result["ci95"] == pytest.approx([-1 / 3, 5 / 3])
    assert (result["wins"], result["ties"], result["losses"]) == (1, 1, 2)
    assert result["n_docs"] == 4 and result["by_stratum"]["math"]["mean_a"] == 2
    pairs = [dict(cluster_id=i, arm=arm, correct=c) for i in (1, 2)
             for arm, hits in (("a", (1, 0)), ("b", (0, 1))) for c in hits]
    assert clustered_paired_bootstrap(pairs, "a", "b", "correct")["ci95"] == [0, 0]
    qa_rows = [dict(arm="teacher", cluster_id=0, f1=1.0)]
    for arm in ("a", "b"):
        for i, task in enumerate(("musique", "multifieldqa_en", "multifieldqa_en")):
            qa_rows.append(dict(arm=arm, task=task, cluster_id=i, f1=float(arm == "a" and i == 0)))
    qa_stats = clustered_paired_bootstrap(qa_rows, "a", "b", "f1", n_boot=100)
    assert qa_stats["diff"] == 0.5 and qa_stats["ci95"] == [0.5, 0.5]


@pytest.fixture
def p0_report():
    report = dict(rows=[], qa_rows=[], id_rows=[],
                  costs=[dict(arm="rwkv384", wall_seconds=900, gpu_minutes=15)],
                  stability=dict(nonfinite_count=0, state_bytes=65536, slot_bytes=2056,
                                 extra_slots=31, spare_bytes=1800))
    for arm in ("rwkv384", "kv415", "scale415_transfer", "scale415_fit", "kda384"):
        candidate = arm == "rwkv384"
        for split in ("8k_32", "32k_24", "64k_12"):
            for i, domain in enumerate(("math", "paper", "code")):
                report["rows"].append(dict(arm=arm, domain=domain, split=split, doc_id=i,
                                           kl=0.1 if candidate else 0.2,
                                           nll=1 + math.log(1.005) if candidate else 1))
        report["qa_rows"].append(dict(arm=arm, cluster_id=0, task="musique", f1=0.5))
        report["id_rows"].append(dict(arm=arm, cluster_id=0, correct=True,
                                      target_retained_any_layer=False,
                                      target_evicted_all_layers=True))
    return report


def test_p0_acceptance_hard_gates(p0_report):
    report = p0_report

    def verdict():
        return evaluate_p0_acceptance(report, n_boot=100)

    assert verdict()["accepted"]
    extra = [dict(r, split="128k_6", nll=2 if r["arm"] == "rwkv384" else 1)
             for r in report["rows"] if r["split"] == "8k_32"]
    report["rows"].extend(extra)
    assert verdict()["ppl_tolerance"]["comparisons"]["128k/kv415"]["status"] == "fail"
    for row in extra:
        row["split"] = "dev"
    assert verdict()["accepted"]
    tied = [dict(r, doc_id=3, kl=0.6 if r["arm"] == "rwkv384" else 0.2)
            for r in report["rows"] if r["split"] == "32k_24" and r["doc_id"] == 0]
    report["rows"].extend(tied)
    result = verdict()
    assert result["kl_budget_win"]["status"] == "inconclusive" and not result["accepted"]
    del report["rows"][-len(tied):]
    report["rows"][0]["nll"] += 1e-5
    result = verdict()
    assert result["ppl_tolerance"]["status"] == "fail" and not result["accepted"]
    report["rows"][0]["nll"] = 1
    report["qa_rows"][0]["f1"] = 0.49
    result = verdict()
    assert result["kl_budget_win"]["status"] == "pass"
    assert result["qa_f1_nonregression"]["status"] == "fail" and not result["accepted"]
    report["qa_rows"][0]["f1"] = 0.5
    report["id_rows"][0]["correct"] = False
    assert verdict()["id_acc_nonregression"]["status"] == "fail"
    report["id_rows"][0]["correct"] = True
    report["stability"]["state_bytes"] += 1
    assert verdict()["stability_and_budget"]["status"] == "fail"
    report["stability"]["state_bytes"] -= 1
    report["costs"] = [dict(wall_seconds=1801)]
    assert verdict()["stability_and_budget"]["status"] == "fail"
    report["costs"] = []
    report["rows"] = [r for r in report["rows"] if r["arm"] != "kda384"]
    assert verdict()["kl_vs_kda"]["status"] == "missing" and not verdict()["accepted"]


def test_p0_conversion_costs_by_seed(p0_report):
    def verdict():
        return evaluate_p0_acceptance(p0_report, n_boot=50)

    p0_report.pop("costs")
    assert verdict()["stability_and_budget"]["status"] == "missing"
    other = dict(arm="kda384", wall_seconds=2100, gpu_minutes=35)
    for costs in ([], [other]):
        p0_report["costs"] = costs
        result = verdict()
        gate = result["stability_and_budget"]
        assert gate["status"] == "missing" and gate["max_seed_wall_seconds"] is None
        assert not result["accepted"] and not result["conversion_accepted"]

    costs = [dict(arm="rwkv384", seed=seed, wall_seconds=seconds, gpu_minutes=seconds / 30)
             for seed in micro_eval.P0_SEEDS for seconds in (1200, 600)]
    p0_report["costs"] = [other, *costs]
    result = verdict()
    gate = result["stability_and_budget"]
    assert gate["max_seed_wall_seconds"] == 1800 and gate["wall_seconds"] == 5400
    assert gate["total_gpu_minutes"] == 180 and gate["within_30min_budget"]
    assert result["accepted"] and result["conversion_accepted"]
    costs[-1]["wall_seconds"] += 1
    assert verdict()["stability_and_budget"]["status"] == "fail"
    costs[-1]["wall_seconds"] -= 1
    for row in p0_report["rows"]:
        if row["arm"] == "kda384":
            row["kl"] = 0.05
    result = verdict()
    assert not result["accepted"] and result["conversion_accepted"]
    assert not evaluate_tiered_acceptance(p0_report, tier="l1", n_boot=50)["conversion_accepted"]


def test_tiered_acceptance(p0_report):
    report = p0_report

    def verdict(tier="l2"):
        return evaluate_tiered_acceptance(report, tier=tier, n_boot=50)

    assert verdict("p0") == dict(tier="p0", **evaluate_p0_acceptance(report, n_boot=50))
    assert verdict("l1")["vt_32k_nonregression"]["status"] == "missing"
    arms = ("rwkv384", "kv415", "scale415_fit")
    report["vt_rows"] = [dict(arm=arm, split="vt_32k", cluster_id=0, score=0.6) for arm in arms]
    assert verdict("l1")["accepted"]
    report["vt_rows"][0]["score"] = 0.59
    assert verdict("l1")["vt_32k_nonregression"]["status"] == "fail"
    report["vt_rows"][0]["score"] = 0.6
    required = ("cot_math_nonregression", "extrapolation_128k", "short_context_sanity",
                "hardware_overhead")
    missing = verdict()
    assert not missing["accepted"] and all(missing[k]["status"] == "missing" for k in required)

    natural = [dict(r, split="128k", nonfinite_count=0) for r in report["rows"]
               if r["split"] == "32k_24"]
    report["rows"].extend(natural)
    vt = [dict(r, split="vt_128k") for r in report["vt_rows"]]
    report["vt_rows"].extend(vt)
    report["cot_rows"] = [
        dict(arm=arm, cluster_id=i, total_tokens=length, eviction_triggered=i == 1,
             correct=arm == "rwkv384" or i == 1)
        for arm in arms for i, length in enumerate((100, 5000))
    ]
    report["sanity_rows"] = [dict(arm=arm, suite="MMLU", score=value, count=500)
                             for arm, value in (("teacher", 0.8), ("rwkv384", 0.788))]
    report["hardware_rows"] = [
        dict(arm=arm, prompt_length=8192, batch_size=b, prefill_ms=10, decode_ms_per_tok=2,
             peak_vram_bytes=100 if b == 1 else 0) for b in (1, 2) for arm in arms
    ]
    result = verdict()
    assert result["accepted"] and result["tier"] == "l2"
    assert result["cot_math_nonregression"]["buckets"]["rwkv384"]["evicted_4k"]["count"] == 1
    sanity = result["short_context_sanity"]
    assert sanity["role"] == "short_context_sanity" and not sanity["discriminative"]
    json.dumps(result, allow_nan=False)
    next(r for r in natural if r["arm"] == "kda384")["nonfinite_count"] = 1
    assert verdict()["extrapolation_128k"]["status"] == "pass"

    report["cot_rows"][1]["correct"] = False
    cot = verdict()["cot_math_nonregression"]
    assert cot["status"] == "fail" and cot["comparisons"]["all"]["status"] == "pass"
    assert cot["comparisons"]["evicted_any"]["status"] == "fail"
    report["cot_rows"][1].update(correct=True, eviction_triggered=False, total_tokens=100)
    assert verdict()["cot_math_nonregression"]["status"] == "missing"
    report["cot_rows"][1].update(eviction_triggered=True, total_tokens=5000)
    for row, key, value, gate in (
        (natural[0], "kl", 0.5, "extrapolation_128k"),
        (natural[0], "nll", 1.1, "extrapolation_128k"),
        (natural[0], "nonfinite_count", 1, "extrapolation_128k"),
        (vt[0], "score", 0.59, "extrapolation_128k"),
        (report["sanity_rows"][1], "score", 0.787, "short_context_sanity"),
        (report["hardware_rows"][0], "prefill_ms", 11.51, "hardware_overhead"),
        (report["hardware_rows"][0], "decode_ms_per_tok", 2.31, "hardware_overhead"),
        (report["hardware_rows"][0], "peak_vram_bytes", 106, "hardware_overhead"),
    ):
        old = row[key]
        row[key] = value
        result = verdict()
        assert result[gate]["status"] == "fail" and not result["accepted"]
        row[key] = old
    report["hardware_rows"].pop()
    assert verdict()["hardware_overhead"]["status"] == "missing"


def test_math500_teacher_exposure_cohorts():
    start = 2595
    lengths = {str(i): start + n for i, n in enumerate((0, 1, 2047, 2048, 4095, 4096))}
    teacher = [dict(arm="teacher", doc_id=i, total_tokens=n, eviction_start=start)
               for i, n in lengths.items()]
    arms = ("rwkv384", "kv415", "scale415_fit")
    # Only the candidate's correct response is long under its own generation policy.
    rows = [dict(arm=arm, cluster_id=i, total_tokens=9000 if i == 0 else 100,
                 eviction_triggered=i == 0, correct=i == (0 if arm == "rwkv384" else 5))
            for arm in arms for i in range(6)]
    result = evaluate_tiered_acceptance(dict(cot_rows=rows + teacher), tier="l2", n_boot=50)
    gate = result["cot_math_nonregression"]
    assert gate["cohort_source"] == "teacher" and gate["status"] == "fail"
    assert gate["comparisons"]["all"]["status"] == "pass"
    assert gate["comparisons"]["evicted_any"]["status"] == "fail"
    for arm in arms:
        buckets = gate["buckets"][arm]
        assert {k: v["count"] for k, v in buckets.items()} == dict(
            all=6, no_eviction=1, evicted_any=5, evicted_2k=3, evicted_4k=1,
        )
        assert buckets["evicted_4k"]["accuracy"] == (0 if arm == "rwkv384" else 1)
    docs = [dict(doc_id=i, correct=i == 0) for i in range(6)]
    assert micro_eval.summarize_cot_buckets(
        docs, eviction_start=start, teacher_lengths=lengths,
    ) == gate["buckets"]["rwkv384"]


def test_p0_conversion_budget_and_slot_ceiling():
    stability = dict(nonfinite_count=0, state_bytes=65536, slot_bytes=2056,
                     extra_slots=31, spare_bytes=1800)

    def budget(costs=(), **changes):
        report = dict(stability=stability | changes, costs=costs)
        return evaluate_p0_acceptance(report, candidate="kda384")["stability_and_budget"]

    assert budget([dict(wall_seconds=1000)] * 2)["status"] == "fail"
    costs = [dict(arm="rwkv384", wall_seconds=2000), dict(arm="kda384", wall_seconds=800),
             dict(arm="kda384", wall_seconds=1000)]
    assert budget(costs)["status"] == "pass"
    costs[-1]["wall_seconds"] += 1
    assert budget(costs)["status"] == "fail"
    assert budget(budget_bytes=65535)["status"] == "fail"
    assert budget(budget_bytes=70000, extra_slots=32)["status"] == "fail"
    assert budget(extra_slots=32)["status"] == "fail"
    assert budget(state_bytes=32 * 2056, spare_bytes=2056)["status"] == "fail"
    assert budget(extra_slots=30)["budget_bytes"] == 65536
    model = SimpleNamespace(config=Lfm3Config())
    spec = micro_eval.P0DeploymentSpec.for_arm("lfm3", "rwkv384")
    net = MicroHeadDPLR(groups=4, heads=16, width=128, blocks=2, rank=128)
    report = micro_eval.evaluate_p0_natural(model, [], {spec: {2: net}})
    assert report["stability"]["state_bytes"] == 131072
    assert report["stability"]["budget_bytes"] == 65536
    assert evaluate_p0_acceptance(report)["stability_and_budget"]["status"] == "fail"


def test_p0_projected_decomposition():
    local = torch.tensor([[[1.0, 0.0], [0.0, 2.0]]])
    far = torch.tensor([[[0.0, 1.0], [2.0, 0.0]]])
    mass = torch.tensor([[0.5, 0.25]])
    proj = torch.tensor([[1.0, -1.0, 1.0, 0.0]])
    gate = torch.tensor([[[0.5], [1.0]]])
    perfect = p0_decomposition_metrics(local, far, far, mass, mass, o_proj=proj, out_gate=gate)
    assert perfect["projected_nmse"] == perfect["orthogonal_nmse"] == 0
    assert perfect["content_cosine"] == 1
    zero = p0_decomposition_metrics(local, far, far, mass, mass, torch.zeros_like(mass))
    assert zero["orthogonal_nmse"] == 1 and zero["along_l_nmse"] == 0
    assert zero["decomposition_error"] == 0
    torch.manual_seed(1)
    vectors = torch.randn(3, 16, 4, 64) * 1000
    stats = p0_decomposition_metrics(*vectors, torch.rand(16, 4), 0.25, 0.6)
    assert stats["decomposition_error"] < 1e-5


@pytest.fixture
def tiny_lfm3():
    torch.manual_seed(15)
    cfg = Lfm3Config(vocab_size=32, hidden_size=32, intermediate_size=32, head_dim=64,
                     num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                     layer_types=["full_attention"], pad_token_id=0, bos_token_id=1, eos_token_id=2)
    return Lfm3ForCausalLM(cfg).eval().requires_grad_(False)


@torch.no_grad()
def test_compact_generate_isolates_requests(tiny_lfm3, monkeypatch):
    monkeypatch.setattr(longbench, "WINDOW", 8)
    spec = micro_eval.P0DeploymentSpec.for_arm("lfm3", "rwkv384", base_slots=6)
    nets = {0: MicroHeadDPLR(groups=1, heads=2, width=64, blocks=1, rank=64)}
    prompts = [torch.randint(3, 32, (1, length)) for length in (27, 22, 19, 18, 1)]
    expected = [longbench.greedy_compact(tiny_lfm3, None, nets, ids, set(), 4,
                                         mode=spec.arm, spec=spec) for ids in prompts]
    layer = tiny_lfm3.model.layers[0].self_attn
    original = layer.forward
    with longbench.compact_policy(tiny_lfm3, spec, nets) as states:
        for ids, tokens in zip(prompts, expected, strict=True):
            generated = tiny_lfm3.generate(ids, do_sample=False, max_new_tokens=4,
                                           eos_token_id=None)
            assert generated[0, ids.size(1):].tolist() == tokens
            if ids.size(1) > 1:
                assert states[0]["cache"][0].item() == ids.size(1) + 3
                assert states[0]["count"].item() == ids.size(1) + 3 - (4 + 8 + 6)
            else:
                assert states[0]["cache"][0].item() == 4
        batch = torch.cat([F.pad(ids, (27 - ids.size(1), 0)) for ids in prompts[:4]])
        generated = tiny_lfm3.generate(batch, attention_mask=batch.ne(0).long(), do_sample=False,
                                       max_new_tokens=4, eos_token_id=None)
        assert generated[:, -4:].tolist() == expected[:4]
        assert states[0]["batch"]["cache"][0].tolist() == [30, 25, 22, 21]
        positions = torch.tensor([[-1, -1], [0, 1]])
        tiny_lfm3(input_ids=batch[:2, :2], position_ids=positions, use_cache=True)
        assert states[0]["batch"]["cache"][0].tolist() == [0, 2]
    assert not states and layer.forward == original


@pytest.mark.parametrize("arm", ["teacher", "kv415", "rwkv384"])
def test_greedy_compact_prompt_slabs(tiny_lfm3, arm, monkeypatch):
    monkeypatch.setattr(longbench, "WINDOW", 8)
    spec = micro_eval.P0DeploymentSpec.for_arm("lfm3", arm, base_slots=6, mode="dir_dplr",
                                               decoupled_gate=True)
    nets = {0: MicroHeadDPLR(1, 2, 64, 1, 64, mode="dir_dplr", decoupled_gate=True)}
    ids = torch.randint(3, 32, (1, 59))
    args = (tiny_lfm3, None, nets, ids, set(), 4)
    whole = longbench.greedy_compact(*args, mode=arm, spec=spec)
    with patch.object(tiny_lfm3, "forward", wraps=tiny_lfm3.forward) as forward:
        tokens = longbench.greedy_compact(*args, mode=arm, spec=spec, prefill_chunk=13)
    assert tokens == whole
    calls = [call.kwargs for call in forward.call_args_list]
    assert [c["input_ids"].size(1) for c in calls] == [13, 13, 13, 13, 7, 1, 1, 1]
    assert torch.equal(torch.cat([c["input_ids"] for c in calls[:5]], 1), ids)
    assert torch.equal(torch.cat([c["position_ids"] for c in calls], 1), torch.arange(62)[None])
    assert calls[0].get("cache") is None
    assert all(c["cache"] is calls[1]["cache"] for c in calls[1:])

    batch = torch.cat((ids, ids.flip(1)))
    targets = [whole, longbench.greedy_compact(tiny_lfm3, None, nets, batch[1:], set(), 4,
                                               mode=arm, spec=spec)]
    positions = torch.arange(62)[None]
    with torch.no_grad(), longbench.compact_policy(tiny_lfm3, spec, nets):
        output = longbench.prefill_compact(tiny_lfm3, batch, positions, prefill_chunk=13)
        steps = [output.logits[:, -1].argmax(-1, keepdim=True)]
        for pos in range(59, 62):
            output = tiny_lfm3(input_ids=steps[-1], cache=output.cache, use_cache=True,
                               position_ids=positions[:, pos:pos + 1], logits_to_keep=1)
            steps.append(output.logits[:, -1].argmax(-1, keepdim=True))
        assert torch.cat(steps, 1).tolist() == targets


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("width", [1412, 1443])
def test_tilelang_decode_logz(width):
    torch.manual_seed(515)
    scores = torch.randn(32, width, device="cuda") * 8
    scores[::2, width // 2:] = -torch.inf
    out = scores.new_empty(len(scores))
    longbench._decode_logz_kernel(width)(scores, out)
    torch.testing.assert_close(out, scores.logsumexp(-1), rtol=1e-6, atol=2e-6)
    single = out.new_empty(8)
    longbench._decode_logz_kernel(width)(scores[:8], single)
    assert torch.equal(single, out[:8])



@pytest.mark.parametrize("salience,prefill", [(True, False), (False, True), (True, True)])
def test_independent_salience_dispatch(tiny_lfm3, monkeypatch, salience, prefill):
    monkeypatch.setattr(longbench, "WINDOW", 8)
    spec = micro_eval.P0DeploymentSpec.for_arm("lfm3", "rwkv384", base_slots=6)
    net = MicroHeadDPLR(1, 2, 64, 1, 64).eval()
    ids = torch.randint(3, 32, (1, 39))
    args = (tiny_lfm3, None, {0: net}, ids, set(), 2)
    with (
        patch.object(base, "_salience_attention_fast", wraps=base._salience_attention_fast) as fast,
        patch.object(net, "chunk_prefill_reads", wraps=net.chunk_prefill_reads) as scan,
    ):
        ref = longbench.greedy_compact(*args, mode=spec.arm, spec=spec, prefill_chunk=13)
        fast.assert_not_called()
        scan.assert_not_called()
        actual = longbench.greedy_compact(*args, mode=spec.arm, spec=spec, prefill_chunk=13,
                                          fast_salience=salience, fast_prefill=prefill)
        assert fast.call_count == (3 if salience else 0)
        assert scan.call_count == (2 if prefill else 0)
        assert actual == ref


@pytest.mark.parametrize("fast_prefill,fast_decode", [(False, True), (True, False), (True, True)])
@torch.no_grad()
def test_compact_fast_serving(tiny_lfm3, fast_prefill, fast_decode, monkeypatch):
    monkeypatch.setattr(longbench, "WINDOW", 8)
    spec = micro_eval.P0DeploymentSpec.for_arm(
        "lfm3", "rwkv384", base_slots=6, cap=3, mode="dir_dplr", decoupled_gate=True,
    )
    net = MicroHeadDPLR(1, 2, 64, 1, 64, mode="dir_dplr", decoupled_gate=True).eval()
    net.d_up.normal_(0, 0.1)
    net.k_up.normal_(0, 0.1)
    net.q_up.normal_(0, 0.1)
    net.rel_w.normal_(0, 0.1)
    net.beta_rel_w.normal_(0, 0.1)
    ids = torch.randint(3, 32, (1, 39))
    pos = torch.arange(40)[None]
    args = tiny_lfm3, spec, {0: net}

    def run(**options):
        with longbench.compact_policy(*args, **options) as states:
            prompt = longbench.prefill_compact(tiny_lfm3, ids, pos, prefill_chunk=13)
            st = states[0]
            assert st["count"].item() == 21
            dtype = torch.float32 if options.get("fast_prefill") else torch.float16
            assert st["state"].dtype == dtype
            step = tiny_lfm3(input_ids=ids[:, -1:], position_ids=pos[:, -1:],
                             cache=prompt.cache, use_cache=True)
            assert st["state"].dtype == torch.float16
            assert st["count"].item() == 22
            return torch.cat((prompt.logits, step.logits), 1)

    with (
        patch.object(net, "chunk_prefill_reads", wraps=net.chunk_prefill_reads) as prefill,
        patch.object(net, "decode_step_fast", wraps=net.decode_step_fast) as decode,
    ):
        baseline = run()
        prefill.assert_not_called()
        decode.assert_not_called()
        actual = run(fast_prefill=fast_prefill, fast_decode=fast_decode)
        assert prefill.call_count == (2 if fast_prefill else 0)
        assert decode.call_count == int(fast_decode)
        if fast_prefill:
            assert prefill.call_args.kwargs["initial_state"].dtype == torch.float32
        if fast_decode:
            assert decode.call_args.kwargs["state"].dtype == torch.float16
    # Compare like-for-like arithmetic independently of per-token FP16 writeback drift.
    expected = baseline
    if fast_prefill:
        with patch.object(net, "chunk_prefill_reads", net.sequential_reads):
            expected = run(fast_prefill=True)
        torch.testing.assert_close(actual, baseline, rtol=2e-4, atol=1e-4)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("arm,count_mode", [("zero_read_384", "neff_unit_groupmean"),
                                           ("kda384", "raw"), ("scale415_fit", "raw")])
@torch.no_grad()
def test_fast_compact_mixed_rows(arm, count_mode, monkeypatch):
    monkeypatch.setattr(longbench, "WINDOW", 8)
    torch.manual_seed(485)
    spec = micro_eval.P0DeploymentSpec.for_arm(
        "qwen", arm, base_slots=6, count_mode=count_mode, cap=3,
    )
    net = MicroHeadDPLR(1, 2, 64, 2, 64, mode=spec.mode).eval()
    net.rel_w.normal_(0, 0.2)
    net.ratio.normal_(0, 0.1)
    length = spec.slots + 4 + 8 + 6
    mask = torch.arange(length) >= torch.tensor([0, 5, 6, 9])[:, None]
    x = torch.randn(4, length + 1, 4, 64)

    def run(fast):
        st = {}
        outputs = []
        # A singleton carrying an explicit mask still uses the decode projection path.
        last = torch.tensor([[True], [True], [True], [False]]) if arm == "kda384" else None
        for slab, valid in [(x[:, :-1], mask), (x[:, -1:], last)]:
            outputs.append(longbench._compact_stream(
                net, spec.slots, spec.cap, spec, st, *slab.split((2, 1, 1), 2),
                mask=valid, fast_prefill=fast, fast_decode=fast,
            ))
        return torch.cat(outputs, 1), st

    expected, ref = run(False)
    actual, st = run(True)
    torch.testing.assert_close(actual, expected, rtol=5e-4, atol=2e-4)
    torch.testing.assert_close(st["count"], ref["count"])
    assert not st["count"][-1].any()
    if spec.local_only:
        assert "state" not in st and net._decode_cache is None
    else:
        assert net._decode_cache is not None
        assert not st["state"][-1].any()
        assert st["state"].dtype == torch.float16



@pytest.mark.parametrize("chunk", [None, 7])
def test_p0_hardware_cached_decode(tiny_lfm3, monkeypatch, chunk):
    monkeypatch.setattr(longbench, "WINDOW", 8)
    teacher = micro_eval.P0DeploymentSpec.for_arm("lfm3", "teacher")
    spec = micro_eval.P0DeploymentSpec.for_arm("lfm3", "rwkv384", base_slots=6)
    net = MicroHeadDPLR(groups=1, heads=2, width=64, blocks=1, rank=64)
    rows = micro_eval.benchmark_p0_hardware(
        tiny_lfm3, {teacher: {}, spec: {0: net}}, prompt_lengths=(22,), batch_sizes=(1, 2),
        decode_steps=2, repeats=2, prefill_chunk=chunk,
    )
    assert {(r["arm"], r["batch_size"]) for r in rows} == {
        (arm, batch) for arm in ("teacher", "rwkv384") for batch in (1, 2)
    }
    for row in rows:
        assert row.get("prefill_chunk") == chunk
        assert row["device"] == "cpu" and row["peak_vram_bytes"] == row["live_vram_bytes"] == 0
        assert row["prefill_ms"] > 0 and row["decode_ms_per_tok"] > 0
        assert row["decode_tok_s"] == pytest.approx(row["batch_size"] * 1000 /
                                                    row["decode_ms_per_tok"])
        expected = net.persistent_bytes() * row["batch_size"] if row["arm"] == spec.arm else 0
        assert row["state_bytes"] == expected
    json.dumps(rows, allow_nan=False)


def test_p0_fit_and_replay_on_lfm3(tiny_lfm3):
    model = tiny_lfm3
    ids = torch.randint(3, 32, (2, 1476))
    net = MicroHeadDPLR(groups=1, heads=2, width=64, blocks=1, rank=64)
    scale = micro_eval.P0DeploymentSpec.for_arm("lfm3", "scale415_fit")
    with micro_eval.p0_policy(model, scale, {0: net}, train=True):
        logits = model(input_ids=ids[:1], use_cache=False, logits_to_keep=3).logits
    logits.square().mean().backward()
    trainable = {k for k, v in net.named_parameters() if v.grad is not None}
    assert trainable == {"ratio", "rel_q_proj", "rel_w"} and net.ratio.grad.abs().sum() > 0

    spec = micro_eval.P0DeploymentSpec.for_arm("lfm3", "rwkv384")
    docs = [ids[0].numpy(), ids[1, :-32].numpy()]
    diagnostics = micro_eval.evaluate_p0_read_interventions(model, docs, spec, {0: net})
    assert len(diagnostics) == 2
    first = diagnostics[0]["interventions"]
    assert first["zero"]["orthogonal_nmse"] == pytest.approx(1)
    assert first["ortho"]["orthogonal_nmse"] == pytest.approx(first["none"]["orthogonal_nmse"])
    assert first["permute"]["projected_nmse"] != first["none"]["projected_nmse"]

    positions = (30, 1400)
    ids[1] = ids[0].clone()
    ids[1, list(positions)] = ids[0, list(reversed(positions))]
    prompts = [dict(cluster_id=3, variant=v, sample=3, depth=2, swapped_positions=positions,
                    prompt=ids[i].tolist(), label=i, options=list(range(3, 11)))
               for i, v in enumerate(("orig", "swap"))]
    result = micro_eval.evaluate_p0_id_pairs(model, prompts, spec, {0: net})
    a, b = result["id_rows"]
    assert result["clusters"][0]["both_correct"] == (a["correct"] and b["correct"])
    assert a["retained_by_layer"][0][0][1] and result["target_nll"] > 0
