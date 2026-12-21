"""Small CPU checks independent of the trained checkpoints."""

import hashlib
import io
import json
import math
from collections import Counter
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers.models.lfm3.modeling_lfm3 import (
    Lfm3Attention,
    Lfm3Config,
    Lfm3ForCausalLM,
    Lfm3RotaryEmbedding,
)
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from any2rwkv.tmix.base import HybridSwaRwkvAttention, _HeavyHitterEvictor
from any2rwkv.tmix.micro_dplr import MicroHeadDPLR
from examples.qwen3_5.modeling import (
    Qwen35RWKVCache,
    Qwen35RWKVConfig,
    Qwen35RWKVForCausalLM,
)

from . import longbench, micro_eval, sample
from .analyze import (
    clustered_paired_bootstrap,
    evaluate_p0_acceptance,
    p0_decomposition_metrics,
    p0_token_metrics,
    stratified_paired_bootstrap,
)
from .compact import compact
from .eval_group import decode, prefill
from .group_data import (
    ensure_lfm3_proportional_rope,
    global_attention_layers,
    p0_byte_budget,
    projections,
    retain,
    rotary_embeddings,
)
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


@pytest.mark.parametrize("arm", ["kda384", "rwkv384", "scale415_fit"])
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


def test_p0_acceptance_hard_gates():
    report = dict(rows=[], qa_rows=[], id_rows=[],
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


def test_p0_fit_and_replay_on_lfm3():
    torch.manual_seed(15)
    cfg = Lfm3Config(vocab_size=32, hidden_size=32, intermediate_size=32, head_dim=64,
                     num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                     layer_types=["full_attention"], pad_token_id=0, bos_token_id=1, eos_token_id=2)
    model = Lfm3ForCausalLM(cfg).eval().requires_grad_(False)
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
