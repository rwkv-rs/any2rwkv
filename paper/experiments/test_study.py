"""Small CPU checks independent of the trained checkpoints."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from any2rwkv.tmix.base import HybridSwaRwkvAttention, _HeavyHitterEvictor
from examples.qwen3_5.modeling import (
    Qwen35RWKVCache,
    Qwen35RWKVConfig,
    Qwen35RWKVForCausalLM,
)

from .compact import compact
from .eval_group import decode, prefill
from .grouped import GroupedState
from .grouped import step as recurrent_step
from .interventions import bucket_means, dense_far, intervene, mixers
from .longbench import score
from .precision import reconstruct
from .realign import independent_positive
from .train_group import calibrate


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
