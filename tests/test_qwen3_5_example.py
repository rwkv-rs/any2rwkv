import json
import math
import shlex
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from copy import copy, deepcopy
from datetime import timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config, Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5ForCausalLM,
    Qwen3_5ForConditionalGeneration,
)
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeForCausalLM,
    Qwen3_5MoeSparseMoeBlock,
)
from transformers.models.rwkv.modeling_rwkv import RwkvAttention, RwkvCache

from any2rwkv.tmix import GQA2RWKVSurgeon
from any2rwkv.tmix.base import rwkv_reference
from any2rwkv.tmix.gqa2rwkv import _parts, exact_gqa_attention
from any2rwkv.utils import DistillConfig
from any2rwkv.utils.cache import LastLayerCache
from any2rwkv.utils.eval import (
    _benchmark_scores,
    _evaluate_distributed,
    _suite_samples,
    compare_benchmarks,
    compare_eval_reports,
    run_lm_eval,
    run_uncheatable_eval,
)
from any2rwkv.utils.protocols import distill_parameter_groups, fit_outputs
from examples.qwen3_5 import convert
from examples.qwen3_5.convert import (
    _CmixLoRALinear,
    _downstream_norm_block_loss,
    _far_query_positions,
    _load_calibration_tokens,
    _load_global_kl_target,
    _sampled_far_targets,
    _training_batches,
    convert_qwen35,
    global_kl_polish,
    load_source,
)
from examples.qwen3_5.eval import _flash_prefill, _measure_model
from examples.qwen3_5.modeling import (
    Qwen35RWKVCache,
    Qwen35RWKVConfig,
    Qwen35RWKVForCausalLM,
    apply_mixed_precision,
)
from examples.qwen3_5.presets import PRESETS


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def test_downstream_norm_block_distillation():
    norm = torch.nn.LayerNorm(3, elementwise_affine=False)
    loss = _downstream_norm_block_loss(norm)
    model = torch.nn.Linear(3, 3, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.eye(3))
    a = torch.tensor([[[1.0, -1.0, 0.5]]])
    b = torch.tensor([[[-0.5, 1.0, 0.25], [1.0, 0.25, 0.8], [0.5, -0.75, 1.0]]])
    train = a.roll(1, dims=-1)
    initial = loss(model(a), train).item()
    validation = [(a, train), (b, b.roll(1, dims=-1))]
    summary = fit_outputs(
        model, [(a, train)], model, loss_fn=loss, val_pairs=validation,
        config=DistillConfig(epochs=4, lr=0.05, batch_size=1),
    )
    assert summary.best_epoch > 0
    assert summary.train_nmse < initial
    assert summary.val_nmse == pytest.approx(
        (loss(model(a), train).item() + 3 * loss(model(b), validation[1][1]).item()) / 4,
    )
    torch.testing.assert_close(loss(b, b), torch.tensor(0.0), atol=1e-7, rtol=0.0)


def test_distillation_projection_and_decay_learning_rates():
    names = ("r_proj.weight", "canonical.k_proj.weight", "6.v_proj.weight", "o_proj.weight",
             "g1", "g_norm.bias", "w0", "6.w1", "7.w2")
    parameters = {name: torch.nn.Parameter(torch.zeros(1)) for name in names}
    groups = distill_parameter_groups(
        parameters.items(), 1.0, 0.02, projection_lr_scale=0.1, full_rate_decay=("w0", "6.w1"),
    )
    rates = {id(parameter): group["lr"] for group in groups for parameter in group["params"]}
    assert tuple(rates[id(parameters[name])] for name in names) == (
        0.1, 0.1, 0.1, 0.1, 1.0, 1.0, 1.0, 1.0, 0.02,
    )


def tiny_qwen(variant, *, layers=2, tied=None):
    width, k_heads, v_heads, q_heads, kv_heads = {
        "2b": (256, 2, 2, 1, 1),
        "27b": (96, 2, 6, 3, 1),
        "35b": (96, 2, 4, 2, 1),
    }[variant]
    config_cls = Qwen3_5MoeTextConfig if variant == "35b" else Qwen3_5TextConfig
    model_cls = Qwen3_5MoeForCausalLM if variant == "35b" else Qwen3_5ForCausalLM
    kwargs = (
        {
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
        }
        if variant == "35b"
        else {"intermediate_size": 64}
    )
    return model_cls(
        config_cls(
            vocab_size=32,
            hidden_size=width,
            num_hidden_layers=layers,
            max_position_embeddings=128,
            layer_types=["linear_attention", "full_attention"] * (layers // 2)
            + ["linear_attention"] * (layers % 2),
            head_dim=256,
            num_attention_heads=q_heads,
            num_key_value_heads=kv_heads,
            linear_num_key_heads=k_heads,
            linear_num_value_heads=v_heads,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_conv_kernel_dim=4,
            tie_word_embeddings=variant == "2b" if tied is None else tied,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
            **kwargs,
        )
    ).eval()


@pytest.mark.parametrize("variant", ["2b", "27b", "35b"])
@torch.no_grad()
def test_conversion_roundtrip(variant, tmp_path):
    torch.manual_seed(42)
    source = tiny_qwen(variant)
    ids = torch.tensor([[3, 4, 5, 6], [5, 6, 7, 8]])
    model, report = convert_qwen35(source, calibration_ids=ids, output_dir=tmp_path)
    assert all(layer["progress"]["final"]["is_complete"] for layer in report["layers"])
    assert (tmp_path / "surgery_report.json").exists()
    for index, layer in enumerate(model.model.layers):
        assert isinstance(layer.tmix, RwkvAttention)
        assert layer.mlp is source.model.layers[index].mlp
    assert isinstance(model.model.layers[0].mlp, Qwen3_5MoeSparseMoeBlock) == (variant == "35b")
    assert (model.config.hidden_size != model.model.rwkv_config.tmix_hidden_size) == (
        variant != "2b"
    )
    config_path = tmp_path / "config.json"
    legacy = json.loads(config_path.read_text())
    legacy.pop("tmix_types", None)
    legacy.pop("keep_gdn", None)
    config_path.write_text(json.dumps(legacy))
    reloaded, info = Qwen35RWKVForCausalLM.from_pretrained(tmp_path, output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    assert reloaded.config.tmix_types == ["rwkv", "rwkv"]
    assert isinstance(AutoModelForCausalLM.from_config(reloaded.config), Qwen35RWKVForCausalLM)
    assert [layer.tmix.head_size for layer in reloaded.model.layers] == [128, 256]
    assert reloaded.config.get_rwkv_config(0).gate_low_rank_dim == (
        2 * reloaded.config.get_rwkv_config(1).gate_low_rank_dim
    )
    full = model(ids, use_cache=False).logits
    torch.testing.assert_close(reloaded(ids, use_cache=False).logits, full)
    prefix = reloaded(ids[:, :2], use_cache=True)
    assert isinstance(prefix.cache, RwkvCache)
    suffix = reloaded(ids[:, 2:], cache=prefix.cache, use_cache=True)
    assert suffix.cache.get_seq_length() == ids.shape[1]
    for index, width in enumerate((128, 256)):
        _, state, _ = suffix.cache.clone().layer_states(
            index, reloaded.model.embed_tokens(ids), training=False
        )
        assert state.shape[-1] == state.shape[-2] == width
    torch.testing.assert_close(suffix.logits, full[:, 2:], atol=1e-5, rtol=1e-4)
    assert reloaded.generate(ids, max_new_tokens=2, do_sample=False).shape[1] >= 5

    padded = torch.cat((torch.zeros_like(ids[:, :1]), ids), dim=1)
    mask = padded != 0
    torch.testing.assert_close(reloaded(padded, attention_mask=mask).logits[:, 1:], full)


@pytest.mark.parametrize("variant", ["2b", "35b"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@torch.no_grad()
def test_hybrid_roundtrip_and_cache(variant, device, tmp_path):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("FlashRWKV2 requires CUDA")
    torch.manual_seed(19)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    source = tiny_qwen(variant, layers=4).to(device, dtype=dtype)
    width = source.config.num_attention_heads * source.config.head_dim
    widened = Qwen35RWKVConfig(source.config, keep_gdn=True, gqa_tmix_hidden_size=2 * width)
    assert widened.get_rwkv_config(1).gate_low_rank_dim == width
    ids = torch.tensor([[3, 4, 5, 6], [5, 6, 7, 8]], device=device)
    model, report = convert_qwen35(
        source, calibration_ids=ids, keep_gdn=True, gqa_tmix_hidden_size=2 * width,
        gqa_gate_low_rank_dim=2 * width, output_dir=tmp_path,
    )
    assert model.config.tmix_types == ["linear_attention", "rwkv"] * 2
    assert model.config.rwkv_layer_configs[0::2] == [None, None]
    assert model.config.rwkv_config["tmix_hidden_size"] == 2 * width
    assert [entry["index"] for entry in report["layers"] if entry.get("retained")] == [0, 2]
    assert report["layers"][1]["errors"][0]["metrics"]["E4_11823_adopted"]
    assert all(
        model.model.layers[i].tmix is source.model.layers[i].linear_attn
        for i in (0, 2)
    )
    bad_configs = model.config.rwkv_layer_configs.copy()
    bad_configs[3] = bad_configs[3] | {"tmix_hidden_size": width}
    with pytest.raises(ValueError, match="share a TimeMix width"):
        Qwen35RWKVConfig(
            source.config, tmix_types=model.config.tmix_types, rwkv_layer_configs=bad_configs,
        )
    model, info = Qwen35RWKVForCausalLM.from_pretrained(
        tmp_path, dtype=dtype, output_loading_info=True,
    )
    assert not info["missing_keys"] and not info["unexpected_keys"]
    model.to(device)
    full = model(ids, use_cache=False).logits
    hidden = model.model.embed_tokens(ids)
    hidden, first = model.model.layers[0](hidden)
    assert first is None
    hidden, first = model.model.layers[1](hidden)
    assert first.shape[-1] == 2 * width
    hidden, carried = model.model.layers[2](hidden, first)
    assert carried is first
    _, carried = model.model.layers[3](hidden, carried)
    assert carried is first
    cache = model(ids[:, :-1], use_cache=True).cache
    assert cache.for_layer(0) is cache
    conv = cache.get_conv_state(0).clone()
    recurrent = cache.get_recurrent_state(0).clone()
    atol, rtol = (0.014, 0.06) if dtype == torch.bfloat16 else (1e-5, 1e-4)

    def check(actual, expected):
        torch.testing.assert_close(actual.float(), expected.float(), atol=atol, rtol=rtol)

    check(model(ids[:, -1:], cache=cache.clone()).logits, full[:, -1:])
    detached = cache.detach()
    detached.get_conv_state(0).zero_()
    detached.get_recurrent_state(0).zero_()
    assert torch.equal(cache.get_conv_state(0), conv)
    assert torch.equal(cache.get_recurrent_state(0), recurrent)
    detached.reset()
    assert detached.get_seq_length() == 0 and detached.get_conv_state(0) is None
    check(model(ids, cache=detached).logits, full)
    for operation in ("batch_select_indices", "reorder_cache"):
        selected = cache.clone()
        order = torch.tensor([1, 1, 0], device=device)
        getattr(selected, operation)(order)
        check(model(ids[order, -1:], cache=selected).logits, full[order, -1:])
    assert model.generate(ids, max_new_tokens=2, num_beams=2).shape[1] >= 5

    padded = torch.tensor([[3, 4, 5, 6], [0, 0, 0, 7], [0, 5, 6, 8]], device=device)
    mask = padded.ne(0)
    cached = _flash_prefill(model, padded, mask)
    assert cached.get_seq_length() == 3
    multi = model(padded[:, -1:], cache=cached).logits
    expected = torch.cat([
        model(row[active].unsqueeze(0), use_cache=False).logits[:, -1:]
        for row, active in zip(padded, mask, strict=True)
    ])
    check(multi, expected)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("recurrent_agqa_rank", [0, 8])
@torch.no_grad()
def test_gqa_frontend_cache_wrap_and_padded_prefill(device, recurrent_agqa_rank):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("FlashRWKV2 requires CUDA")
    torch.manual_seed(42)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    config = tiny_qwen("2b", layers=4).config
    config.num_attention_heads = 2
    source = Qwen3_5ForCausalLM(config).eval().to(device, dtype=dtype)
    ids = torch.randint(3, 32, (4, 36), device=device)
    model, report = convert_qwen35(
        source, calibration_ids=ids, keep_gdn=True, gqa_qk_norm=True, gqa_rope=True,
        sliding_window_size=16, attention_sink_size=4, recurrent_agqa_rank=recurrent_agqa_rank,
    )
    for layer in (1, 3):
        assert report["layers"][layer]["gqa_recall"]["recall_1024_hit_at_1"] >= 0.90
    ids = torch.randint(3, 32, (3, 35), device=device)
    atol = 0.035 if device == "cuda" else 1e-4
    rtol = 0.05 if device == "cuda" else 0

    def check(actual, expected):
        torch.testing.assert_close(actual.float(), expected.float(), atol=atol, rtol=rtol)

    if recurrent_agqa_rank:
        initial = model(ids, use_cache=True)
        for index in (1, 3):
            mixer = model.model.layers[index].tmix
            mixer.recurrent_k_up.weight.normal_(std=0.25)
            mixer.recurrent_v_up.weight.normal_(std=0.25)
        mixer = model.model.layers[1].tmix
        hidden = torch.randn(3, 35, config.hidden_size, device=device, dtype=dtype)
        actual, _ = mixer(hidden, None)
        torch.testing.assert_close(
            actual[:, :16], exact_gqa_attention(source.model.layers[1].self_attn, hidden[:, :16]),
            atol=1e-3 if device == "cuda" else 1e-5, rtol=0.01 if device == "cuda" else 0,
        )
        updated = model(ids, use_cache=True)
        assert torch.equal(updated.logits[:, :16], initial.logits[:, :16])
        assert not torch.equal(updated.logits[:, 16:], initial.logits[:, 16:])
        for before, after in zip(
            initial.cache.swa_states[1], updated.cache.swa_states[1], strict=True,
        ):
            assert torch.equal(before, after)

    full = model(ids, use_cache=False).logits
    for prefix_length in (2, 6, 19):
        prefix = model(ids[:, :prefix_length], use_cache=True)
        check(prefix.logits, full[:, :prefix_length])
        suffix = model(ids[:, prefix_length:], cache=prefix.cache)
        check(suffix.logits, full[:, prefix_length:])
    cache = model(ids[:, :2]).cache
    states = cache.swa_states.copy()
    for index in range(2, ids.shape[1]):
        output = model(ids[:, index : index + 1], cache=cache)
        check(output.logits, full[:, index : index + 1])
        assert cache.get_seq_length() == index + 1
        assert all(cache.swa_states[i] is state for i, state in states.items())
    state = cache.swa_states[1]
    kv_heads = source.config.num_key_value_heads
    assert kv_heads < source.config.num_attention_heads
    kv_shape = (kv_heads * 256, source.config.hidden_size)
    assert model.model.layers[1].tmix.k_proj.weight.shape == kv_shape
    assert model.model.layers[1].tmix.v_proj.weight.shape == kv_shape
    assert state.sink_k.shape == state.sink_v.shape == (3, kv_heads, 4, 256)
    assert state.win_k.shape == state.win_v.shape == (3, kv_heads, 16, 256)
    assert state.pos_z.shape == (3, 2, 0)
    assert state.row_pos.tolist() == [35, 35, 35]
    assert state.sink_pos[0].tolist() == list(range(4))
    assert sorted(state.win_pos[0].tolist()) == list(range(19, 35))

    padded = ids.clone()
    padded[1, :-1] = 0
    padded[2, :12] = 0
    mask = padded.ne(0)
    positions = (mask.cumsum(1) - 1).clamp_min(0)
    expected = torch.cat([
        model(row[active][None], use_cache=False).logits[:, -1:]
        for row, active in zip(padded, mask, strict=True)
    ])
    check(model(padded, attention_mask=mask, position_ids=positions,
                use_cache=False).logits[:, -1:], expected)
    bucketed = _flash_prefill(model, padded, mask)
    assert bucketed.swa_states[1].row_pos.tolist() == [34, 0, 22]
    check(model(padded[:, -1:], cache=bucketed.clone()).logits, expected)
    direct = model(padded[:, :-1], attention_mask=mask[:, :-1], use_cache=True)
    check(model(padded[:, -1:], cache=direct.cache).logits, expected)
    order = torch.tensor([2, 0, 0, 1], device=device)
    bucketed.reorder_cache(order)
    check(model(padded[order, -1:], cache=bucketed).logits, expected[order])
    bucketed.reset(torch.tensor([0], device=device))
    assert bucketed.swa_states[1].row_pos[0] == 0
    assert (bucketed.swa_states[1].win_pos[0] == -1).all()


def _activate_far_retrieval(mixer):
    mixer.recurrent_q_up.normal_(std=0.2)
    mixer.recurrent_write_gate.weight.normal_(std=0.2)
    mixer.recurrent_write_gate.bias.normal_(std=0.1)
    mixer.recurrent_router_stats.normal_(std=0.2)


@contextmanager
def _forbid_cuda_sync(device):
    if device == "cpu":
        yield
        return
    previous_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        yield
    finally:
        torch.cuda.set_sync_debug_mode(previous_mode)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("recurrent_rope", [True, False])
@pytest.mark.parametrize(("rank", "retrieval"), [(0, False), (8, False), (0, True), (8, True)])
@torch.no_grad()
def test_eviction_padded_prefill_chunk_and_single_token_decode(
    device, recurrent_rope, rank, retrieval,
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("FlashRWKV2 requires CUDA")
    torch.manual_seed(123)
    source_config = tiny_qwen("2b").config
    source_config.num_attention_heads = 2
    source = Qwen3_5ForCausalLM(source_config)
    config = Qwen35RWKVConfig(
        source_config, keep_gdn=True, gqa_qk_norm=True, gqa_rope=True,
        sliding_window_size=8, attention_sink_size=2, recurrent_agqa_rank=rank,
        recurrent_on_eviction=True, recurrent_rope=recurrent_rope, recurrent_shortcut=False,
        recurrent_q_rank=8 if retrieval else 0, recurrent_write_gate=retrieval,
        recurrent_router_stats=retrieval,
    )
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    surgeon = GQA2RWKVSurgeon(
        frontend_kwargs=config.gqa_frontend_kwargs(), target_config=config.get_rwkv_config(1),
        layer_idx=1,
    )
    attention = source.model.layers[1].self_attn.to(device, dtype)
    spec = surgeon.step0_load_architecture(attention)
    calibration = torch.randn(4, 35, config.hidden_size, device=device, dtype=dtype)
    surgeon.step1_math_init(attention, spec, calibration)
    mixer = spec.target
    mixer.w2.normal_(std=0.02)
    mixer.a2.normal_(std=0.02)
    if rank:
        mixer.recurrent_k_up.weight.normal_(std=0.2)
        mixer.recurrent_v_up.weight.normal_(std=0.2)
    if retrieval:
        _activate_far_retrieval(mixer)
    hidden = torch.randn(3, 35, config.hidden_size, device=device, dtype=dtype)
    mask = torch.arange(35, device=device)[None] >= torch.tensor([0, 4, 12], device=device)[:, None]
    full = mixer(hidden, attention_mask=mask)[0]
    cache = Qwen35RWKVCache(config)
    results = [mixer(hidden[:, :12], attention_mask=mask[:, :12], cache=cache)[0]]
    # This chunk evicts both cached and newly projected tokens.
    results.append(mixer(hidden[:, 12:22], cache=cache)[0])
    state = cache.swa_states[1]
    assert state.win_w_lr.shape == (3, 8, mixer.w1.shape[1])
    assert state.win_a_lr.shape == (3, 8, mixer.a1.shape[1])
    assert state.win_k_raw.shape == (3, 1, 8, 256 if rank or not recurrent_rope else 0)
    with _forbid_cuda_sync(device):
        for i in range(22, hidden.shape[1]):
            results.append(mixer(hidden[:, i:i + 1], cache=cache)[0])
    assert cache.swa_states[1] is state
    assert state.row_pos.tolist() == [35, 31, 23]
    error = (torch.cat(results, 1).float() - full.float()).abs().max()
    assert error < (1e-3 if device == "cuda" else 1e-5)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@torch.no_grad()
def test_far_retrieval_bitwise_decode_across_eviction(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("FlashRWKV2 requires CUDA")
    source = tiny_qwen("2b").config
    source.max_position_embeddings = 2048
    config = Qwen35RWKVConfig(
        source, keep_gdn=True, gqa_rope=True, sliding_window_size=1024, attention_sink_size=4,
        recurrent_on_eviction=True, recurrent_shortcut=False, recurrent_q_rank=8,
        recurrent_write_gate=True, recurrent_router_stats=True,
    )
    mixer = apply_mixed_precision(Qwen35RWKVForCausalLM(config).model.layers[1].tmix.to(device))
    # Only the residual query can read the key on channel 65, outside partial RoPE.
    for proj in (mixer.r_proj, mixer.k_proj, mixer.v_proj):
        proj.weight.zero_()
    mixer.r_proj.weight[64, 0] = mixer.k_proj.weight[65, 1] = mixer.v_proj.weight[0, 2] = 1
    mixer.o_proj.weight.copy_(torch.eye(256))
    mixer.recurrent_q_down[0, 64, 0] = mixer.recurrent_q_up[0, 0, 65] = 1
    mixer.recurrent_write_gate.weight.fill_(1)
    mixer.recurrent_write_gate.bias.fill_(0.25)
    mixer.recurrent_router_stats.fill_(0.25)
    hidden = torch.zeros(2, 1042, 256, device=device, dtype=torch.bfloat16)
    hidden[:, :, 0] = hidden[:, 8, 1] = 1
    hidden[0, 8, 2], hidden[1, 8, 2] = 1, -1
    mask = torch.arange(1042, device=device)[None] >= torch.tensor([[1], [4]], device=device)
    full = mixer(hidden, attention_mask=mask)[0]
    # Both rows evict column 8 at column 1032, despite different numbers of active tokens.
    assert (full[0, 1032:, 0] > 1).all() and (full[1, 1032:, 0] < -1).all()
    for parts in ([1028, 10, 4], [1028] + [1] * 14):
        cache = Qwen35RWKVCache(config)
        result = torch.cat([
            mixer(chunk, attention_mask=mask[:, :1028] if i == 0 else None, cache=cache)[0]
            for i, chunk in enumerate(hidden.split(parts, dim=1))
        ], dim=1)
        assert torch.equal(result, full)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@torch.no_grad()
def test_dual_recurrent_state_eviction_prefill_chunks_and_decode(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(49)
    source = tiny_qwen("2b").config
    source.max_position_embeddings = 2048
    source.num_attention_heads = 2
    config = Qwen35RWKVConfig(
        source, keep_gdn=True, gqa_qk_norm=True, gqa_rope=True,
        sliding_window_size=1024, attention_sink_size=4, dual_recurrent_state=True,
        recurrent_on_eviction=True, recurrent_rope=False, recurrent_shortcut=False,
        recurrent_agqa_rank=8, recurrent_q_rank=8, recurrent_write_gate=True,
    )
    mixer = Qwen35RWKVForCausalLM(config).model.layers[1].tmix.to(device)
    if device == "cuda":
        apply_mixed_precision(mixer)
    mixer.recurrent_q_up.normal_()
    mixer.recurrent_k_up.weight.normal_()
    mixer.recurrent_v_up.weight.normal_()
    mixer.kernel_state_p.normal_(std=0.45)
    mixer.kernel_state_wq.normal_(std=0.03)
    mixer.kernel_state_mu_k.normal_(std=0.1)
    # Expose the first head's conditional read directly after the local-only prefix.
    mixer.kernel_state_mass.bias.fill_(100)
    mixer.kernel_state_content_logit.fill_(100)
    mixer.kernel_state_res_logit.fill_(100)
    mixer.g1.zero_()
    mixer.g2.fill_(0)
    mixer.g2[0].fill_(2)
    mixer.o_proj.weight.zero_()
    mixer.o_proj.weight[:, :256].copy_(torch.eye(256))
    hidden = torch.randn(2, 1051, 256, device=device, dtype=mixer.r_proj.weight.dtype)
    mask = torch.arange(1051, device=device)[None] >= torch.tensor([[0], [6]], device=device)
    full_cache = Qwen35RWKVCache(config)
    full = mixer(hidden, attention_mask=mask, cache=full_cache)[0]
    assert not full[~mask].count_nonzero()
    assert full_cache.layers[1]._recurrent_states[0].shape == (2, 4, 256, 256)
    z = full_cache.swa_states[1].pos_z
    assert z.dtype == torch.float32 and z.shape == (2, 2, 256)
    for row, pad in enumerate((0, 6)):
        x = hidden[row:row + 1, pad:]
        pos = torch.arange(x.size(1), device=device)[None]
        _, _, _, q, k, v, *_ = mixer._frontend_inputs(x, pos, None)
        key = k[0, 4:-1024].float() - mixer.kernel_state_mu_k
        phi = (torch.einsum("thd,hjd->thj", key, mixer.kernel_state_p) / 16).clamp(-20, 20).exp()
        torch.testing.assert_close(z[row], phi.sum(0), atol=1e-5, rtol=2e-5)
        pi = (
            q[0, 1028:, 0].float() @ mixer.kernel_state_wq[0] + mixer.kernel_state_bq[0]
        ).softmax(-1)
        weights = (pi @ phi[:, 0].T).tril()
        expected = (weights / weights.sum(-1, keepdim=True)) @ v[0, 4:-1024, 0].float()
        actual = full[row, pad + 1028:].float()
        assert (expected - actual).norm() < (0.005 if device == "cuda" else 1e-5) * expected.norm()

    cache = Qwen35RWKVCache(config)
    parts = [mixer(hidden[:, :11], attention_mask=mask[:, :11], cache=cache)[0]]
    parts.append(mixer(hidden[:, 11:1040], cache=cache)[0])
    parts.append(mixer(hidden[:, 1040:1045], cache=cache)[0])
    state = cache.swa_states[1]
    with _forbid_cuda_sync(device):
        for i in range(1045, hidden.size(1)):
            parts.append(mixer(hidden[:, i:i + 1], cache=cache)[0])
    assert state is cache.swa_states[1]
    torch.testing.assert_close(state.pos_z, z, atol=1e-5, rtol=2e-5)
    expected = full[:, 1028:].float()
    error = (torch.cat(parts, 1)[:, 1028:].float() - expected).norm()
    assert error < (0.005 if device == "cuda" else 1e-5) * expected.norm()
    indices = torch.tensor([1, 0], device=device)
    copied = Qwen35RWKVCache(config)
    copied.copy_frontend_rows(cache, indices, 2)
    torch.testing.assert_close(copied.swa_states[1].pos_z, z.flip(0))
    cache.batch_select_indices(indices)
    cache.reset(indices[:1])
    torch.testing.assert_close(cache.swa_states[1].pos_z[0], z[1])
    assert not cache.swa_states[1].pos_z[1].count_nonzero()


@pytest.mark.parametrize("window,evict,slots", [(16, True, -1), (0, True, 1), (8, False, 1)])
def test_salience_requires_window_eviction(window, evict, slots):
    with pytest.raises(ValueError, match="heavy_hitter_slots"):
        Qwen35RWKVConfig(
            tiny_qwen("2b").config, sliding_window_size=window,
            recurrent_on_eviction=evict, heavy_hitter_slots=slots,
        )


def _assert_salience_close(actual, expected):
    # Sequence and batch shapes can change GEMM reductions, never cache positions.
    if not expected.is_floating_point() or not expected.numel():
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        return
    if not expected.is_cuda:
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    error = (actual.float() - expected.float()).norm()
    tolerance = 5e-3 if expected.is_cuda else 1e-5
    assert error == 0 or error < tolerance * expected.float().norm()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(("window", "positive"), [(16, False), (16, True), (32, False), (32, True)])
@torch.no_grad()
def test_salience_prefill_continuation_and_decode(device, window, positive):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(111)
    source = tiny_qwen("2b").config
    source.num_attention_heads, source.num_key_value_heads = 4, 2
    config = Qwen35RWKVConfig(
        source, keep_gdn=True, gqa_qk_norm=True, gqa_rope=True,
        sliding_window_size=window, attention_sink_size=4, heavy_hitter_slots=8,
        recurrent_on_eviction=True, recurrent_rope=False, recurrent_shortcut=window == 32,
        dual_recurrent_state=positive, recurrent_write_gate=True, recurrent_agqa_rank=8,
        recurrent_q_rank=8, recurrent_router_stats=True,
    )
    mixer = Qwen35RWKVForCausalLM(config).model.layers[1].tmix.to(device)
    if device == "cuda":
        apply_mixed_precision(mixer)
    mixer.w2.normal_(std=0.02)
    mixer.a2.normal_(std=0.02)
    mixer.recurrent_write_gate.weight.normal_()
    mixer.recurrent_k_up.weight.normal_()
    mixer.recurrent_v_up.weight.normal_()
    mixer.recurrent_q_up.normal_()
    if mixer.recurrent_shortcut:
        mixer.r_k.normal_(std=0.1)
    if positive:
        mixer.kernel_state_res_logit.fill_(2)
        mixer.kernel_state_content.weight_out.normal_(std=0.05)
        mixer.kernel_state_mass.weight_out.normal_(std=0.05)
        mixer.kernel_state_res.weight_out.normal_(std=0.05)
    hidden = torch.randn(2, 83, 256, device=device, dtype=mixer.r_proj.weight.dtype)
    mask = torch.arange(83, device=device)[None] >= torch.tensor([[0], [5]], device=device)

    def run(parts):
        cache = Qwen35RWKVCache(config)
        outputs = []
        offset = 0
        for length in parts:
            x = hidden[:, offset:offset + length]
            active = None if offset else mask[:, :length]
            with _forbid_cuda_sync(device if offset and length == 1 else "cpu"):
                outputs.append(mixer(x, attention_mask=active, cache=cache)[0])
            offset += length
        return torch.cat(outputs, 1), cache

    full, reference = run([83])
    assert not full[~mask].count_nonzero()
    expected = reference.swa_states[1]
    assert expected.sal_score.dtype == expected.win_sal.dtype == torch.float32
    assert expected.sal_k_raw.shape == (2, 2, 8, 256)
    assert not torch.equal(expected.sal_pos[:, 0], expected.sal_pos[:, 1])
    for row, pad in enumerate((0, 5)):
        unpadded = mixer(hidden[row:row + 1, pad:], cache=Qwen35RWKVCache(config))[0]
        _assert_salience_close(unpadded[0], full[row, pad:])
    for parts in ([12, window - 6, 9, 68 - window], [12] + [1] * 71):
        output, cache = run(parts)
        _assert_salience_close(output, full)
        for actual, target in zip(cache.swa_states[1], expected, strict=True):
            _assert_salience_close(actual, target)
        _assert_salience_close(
            cache.layers[1]._recurrent_states[0], reference.layers[1]._recurrent_states[0],
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("slots", [0, 8])
@torch.no_grad()
def test_dual_recurrent_state_decode_graph_replays_evictions(slots):
    torch.manual_seed(91)
    source = tiny_qwen("2b")
    config = Qwen35RWKVConfig(
        source.config, keep_gdn=True, gqa_qk_norm=True, gqa_rope=True,
        sliding_window_size=1024, attention_sink_size=4, dual_recurrent_state=True,
        recurrent_on_eviction=True, recurrent_shortcut=False, recurrent_router_stats=True,
        heavy_hitter_slots=slots,
    )
    model = apply_mixed_precision(Qwen35RWKVForCausalLM(config).eval().cuda())
    mixer = model.model.layers[1].tmix
    mixer.kernel_state_res_logit.fill_(2)
    mixer.kernel_state_mass.bias.fill_(6)
    mixer.kernel_state_content_logit.fill_(3)
    mixer.kernel_state_p.normal_(std=0.5)
    ids = torch.randint(3, 31, (2, 1036 + slots), device="cuda")
    ids[0, :3] = 0
    mask = ids[:, :1028].ne(0)

    def run(graph):
        model.enable_decode_cuda_graph(graph)
        cache = model(ids[:, :1028], attention_mask=mask, use_cache=True).cache
        state = cache.swa_states[1]
        assert not state.pos_z.count_nonzero()
        outputs = [model(ids[:, 1028:1029], cache=cache).logits.clone()]
        captured = model._decode_graph
        assert (captured is not None) == graph
        with _forbid_cuda_sync("cuda"):
            for i in range(1029, ids.size(1)):
                outputs.append(model(ids[:, i:i + 1], cache=cache).logits.clone())
                assert model._decode_graph is captured
                assert cache.swa_states[1] is state
        assert state.row_pos.tolist() == [1033 + slots, 1036 + slots]
        assert (state.pos_z > 0).all()
        return torch.cat(outputs, 1), state, cache.layers[1]._recurrent_states[0]

    eager = run(False)
    captured = run(True)
    if slots:
        full = model(ids, attention_mask=ids.ne(0), use_cache=True)
        _assert_salience_close(captured[0], full.logits[:, 1028:])
        for actual, target in zip(captured[1], full.cache.swa_states[1], strict=True):
            _assert_salience_close(actual, target)
        _assert_salience_close(captured[2], full.cache.layers[1]._recurrent_states[0])
    for reference, replayed in zip(eager, captured, strict=True):
        torch.testing.assert_close(reference, replayed, atol=0, rtol=0)


@pytest.mark.parametrize(("variant", "device", "recurrent_rope"), [
    ("27b", "cpu", None), ("27b", "cuda", None), ("35b", "cuda", None),
    ("27b", "cuda", True), ("35b", "cuda", False),
])
@torch.no_grad()
def test_hybrid_decode_graph_and_generate(variant, device, recurrent_rope):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(75)
    source = tiny_qwen(variant)
    eviction = recurrent_rope is not None
    config = Qwen35RWKVConfig(
        source.config, keep_gdn=True, gqa_qk_norm=True, gqa_rope=True,
        sliding_window_size=8, attention_sink_size=4, recurrent_agqa_rank=8,
        recurrent_on_eviction=eviction, recurrent_rope=recurrent_rope is not False,
        recurrent_shortcut=not eviction, recurrent_q_rank=8 if eviction else 0,
        recurrent_write_gate=eviction, recurrent_router_stats=eviction,
        recurrent_readout_rank=8 if eviction else 0,
    )
    model = Qwen35RWKVForCausalLM(config)
    model.model.layers[0].tmix = source.model.layers[0].linear_attn
    for layer, original in zip(model.model.layers, source.model.layers, strict=True):
        layer.mlp = original.mlp
    model.eval().to(device)
    if device == "cuda":
        apply_mixed_precision(model)
    if variant == "35b":
        model.enable_decode_cuda_graph()
        prefix = torch.tensor([[3, 4, 5]], device=device)
        cache = model(prefix, use_cache=True).cache
        model(prefix[:, -1:], cache=cache)
        assert model._decode_graph is None  # grouped_mm reads expert offsets on the host.
        for layer in model.model.layers:
            layer.mlp.experts.config._experts_implementation = "batched_mm"
    mixer = model.model.layers[1].tmix
    mixer.recurrent_k_up.weight.normal_(std=0.1)
    mixer.recurrent_v_up.weight.normal_(std=0.1)
    if eviction:
        _activate_far_retrieval(mixer)
        mixer.recurrent_readout_b.normal_(std=0.2)
    options = dict(
        max_new_tokens=12, do_sample=False, eos_token_id=None,
        output_logits=True, return_dict_in_generate=True,
    )
    for batch in (3, 1, 2):
        ids = torch.randint(3, 32, (batch, 20), device=device)
        prompt = ids[:, :5].clone()
        if batch > 1:
            prompt[0, :3] = 0
        mask = prompt.ne(0)
        model.enable_decode_cuda_graph(False)
        eager = model.generate(prompt, attention_mask=mask, **options)
        full = model(ids, use_cache=False).logits
        model.enable_decode_cuda_graph()
        generated = model.generate(prompt, attention_mask=mask, **options)
        assert (model._decode_graph is not None) == (device == "cuda")
        assert torch.equal(generated.sequences, eager.sequences)
        assert torch.equal(torch.stack(generated.logits), torch.stack(eager.logits))
        assert generated.cache.get_seq_length() == generated.sequences.shape[1] - 1
        assert torch.equal(generated.cache.swa_states[1].row_pos, mask.sum(1) + 11)
        for actual, expected in zip(
            generated.cache.swa_states[1], eager.cache.swa_states[1], strict=True,
        ):
            assert torch.equal(actual, expected)

        cache = model(ids[:, :2], use_cache=True).cache
        state = cache.swa_states[1]
        lengths = cache._stream_lengths
        outputs = [model(ids[:, 2:3], cache=cache).logits]
        graph = model._decode_graph
        assert (graph is not None) == (device == "cuda")
        with _forbid_cuda_sync(device):
            for i in range(3, ids.shape[1]):
                result = model(ids[:, i : i + 1], cache=cache)
                outputs.append(result.logits)
                assert result.cache is cache and cache.get_seq_length() == i + 1
                assert cache._stream_lengths is lengths and cache.swa_states[1] is state
                assert model._decode_graph is graph
        assert lengths.tolist() == state.row_pos.tolist() == [20] * batch
        atol, rtol = (0.035, 0.05) if device == "cuda" else (1e-5, 1e-4)
        torch.testing.assert_close(torch.cat(outputs, 1), full[:, 2:], atol=atol, rtol=rtol)

        # Only generation can assume the last token is active.
        masked = torch.zeros_like(ids[:, :1])
        prepared = model.prepare_inputs_for_generation(
            ids, next_sequence_length=1, cache=cache, attention_mask=torch.ones_like(ids),
        )
        assert prepared["attention_mask"] is None
        model(ids[:, :1], cache=cache, attention_mask=masked)
        assert model._decode_graph is None
        assert cache.swa_states[1].row_pos.tolist() == [20] * batch
    model(ids[:, :1], cache=cache)
    cache.reset(torch.tensor([0], device=device))
    model(ids[:, :1], cache=cache)
    assert cache.swa_states[1].row_pos.tolist() == [1, 22]
    model(ids[:, :1], cache=cache)
    assert (model._decode_graph is not None) == (device == "cuda")
    model.train()
    assert not model._use_decode_cuda_graph and model._decode_graph is None


@pytest.mark.parametrize(("variant", "q_heads", "kv_heads"), [("27b", 24, 4), ("35b", 16, 2)])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@torch.no_grad()
def test_large_variant_gqa_padded_cache(variant, q_heads, kv_heads, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("FlashRWKV2 requires CUDA")
    torch.manual_seed(42)
    source_config = tiny_qwen(variant).config
    source_config.num_attention_heads = q_heads
    source_config.num_key_value_heads = kv_heads
    config = Qwen35RWKVConfig(
        source_config, keep_gdn=True, gqa_qk_norm=True, gqa_rope=True,
        sliding_window_size=8, attention_sink_size=2,
    )
    model = Qwen35RWKVForCausalLM(config).eval().to(device)
    if device == "cuda":
        apply_mixed_precision(model)
    padded = torch.tensor([[3, 4, 5, 6, 7], [0, 0, 0, 0, 8], [0, 0, 5, 6, 9]], device=device)
    mask = padded.ne(0)
    cache = _flash_prefill(model, padded, mask)
    state = cache.swa_states[1]
    assert state.sink_k.shape == (3, kv_heads, 2, 256)
    assert state.win_v.shape == (3, kv_heads, 8, 256)
    logits = model(padded[:, -1:], cache=cache).logits
    expected = torch.cat([
        model(row[active][None], use_cache=False).logits[:, -1:]
        for row, active in zip(padded, mask, strict=True)
    ])
    atol, rtol = (0.025, 0.06) if device == "cuda" else (1e-5, 1e-4)
    torch.testing.assert_close(logits.float(), expected.float(), atol=atol, rtol=rtol)


@pytest.mark.parametrize("eviction", [False, True])
def test_gqa_frontend_checkpointed_gradient_and_reload(tmp_path, eviction):
    torch.manual_seed(73)
    config = Qwen35RWKVConfig(
        tiny_qwen("27b").config, keep_gdn=True, gqa_qk_norm=True, gqa_rope=True,
        sliding_window_size=16, attention_sink_size=4, recurrent_agqa_rank=8,
        recurrent_on_eviction=eviction, recurrent_rope=not eviction,
        recurrent_shortcut=not eviction,
        recurrent_q_rank=8, recurrent_write_gate=True, recurrent_router_stats=True,
        recurrent_readout_rank=8,
    )
    model = Qwen35RWKVForCausalLM(config).train()
    model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    ids = torch.randint(3, 32, (2, 24))
    outputs = model(ids, use_cache=True)
    assert outputs.cache is None
    mixer = model.model.layers[1].tmix
    adapters = (
        mixer.recurrent_k_up.weight, mixer.recurrent_v_up.weight, mixer.recurrent_q_up,
        mixer.recurrent_readout_b, mixer.recurrent_write_gate.weight,
        mixer.recurrent_write_gate.bias, mixer.recurrent_router_stats,
    )
    params = (mixer.q_norm.weight, mixer.k_norm.weight, mixer.recurrent_router.weight,
              mixer.r_proj.weight, mixer.k_proj.weight, mixer.v_proj.weight, mixer.w0, *adapters)
    grads = torch.autograd.grad(outputs.logits.square().mean(), params)
    assert all(grad.isfinite().all() and grad.abs().max() > 0 for grad in grads)
    with torch.no_grad():
        for weight, grad in zip(adapters, grads[-len(adapters):], strict=True):
            weight.add_(grad.sign(), alpha=-0.01)
    down_grads = torch.autograd.grad(
        model(ids, use_cache=False).logits.square().mean(),
        (mixer.recurrent_k_down.weight, mixer.recurrent_v_down.weight, mixer.recurrent_q_down),
    )
    assert all(grad.isfinite().all() and grad.abs().max() > 0 for grad in down_grads)

    model = apply_mixed_precision(model.eval())
    model.save_pretrained(tmp_path)
    restored, info = Qwen35RWKVForCausalLM.from_pretrained(
        tmp_path, dtype=None, output_loading_info=True,
    )
    assert not info["missing_keys"] and not info["unexpected_keys"]
    assert restored.config.sliding_window_size == 16 and restored.config.attention_sink_size == 4
    assert restored.config.gqa_qk_norm and restored.config.gqa_rope
    assert restored.config.recurrent_agqa_rank == 8
    assert restored.config.recurrent_q_rank == 8
    assert restored.config.recurrent_readout_rank == 8
    assert restored.config.recurrent_write_gate and restored.config.recurrent_router_stats
    mixer = restored.model.layers[1].tmix
    assert mixer.recurrent_on_eviction == eviction
    assert mixer.recurrent_rope != eviction and mixer.recurrent_shortcut != eviction
    assert mixer.q_norm.weight.dtype == mixer.k_norm.weight.dtype == torch.float32
    assert mixer.recurrent_router.weight.dtype == mixer.recurrent_router.bias.dtype == torch.float32
    assert mixer.r_proj.weight.dtype == torch.bfloat16
    for name in (
        "recurrent_k_down.weight", "recurrent_k_up.weight",
        "recurrent_v_down.weight", "recurrent_v_up.weight",
        "recurrent_q_down", "recurrent_q_up",
        "recurrent_write_gate.weight", "recurrent_write_gate.bias", "recurrent_router_stats",
        "recurrent_readout_a", "recurrent_readout_c", "recurrent_readout_b",
    ):
        weight = mixer.get_parameter(name)
        assert weight.dtype == torch.float32
        assert torch.equal(weight, model.model.layers[1].tmix.get_parameter(name))
    assert not any("lora_" in name for name in restored.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(
            restored(ids, use_cache=False).logits, model(ids, use_cache=False).logits,
        )


@torch.no_grad()
def test_global_kl_adds_far_readout_without_changing_cache(tmp_path):
    torch.manual_seed(17)
    source = tiny_qwen("27b")
    config = Qwen35RWKVConfig(
        source.config, keep_gdn=True, sliding_window_size=5, attention_sink_size=2,
        recurrent_on_eviction=True, recurrent_q_rank=8, gqa_rope=True,
    )
    assert "recurrent_readout_rank" not in config.gqa_frontend_kwargs()
    original = Qwen35RWKVForCausalLM(config).eval()
    original.save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="positive sliding_window_size"):
        Qwen35RWKVConfig(source.config, keep_gdn=True, dual_recurrent_state=True)
    upgraded = _load_global_kl_target(
        tmp_path, source, "cpu", torch.float32, recurrent_readout_rank=8,
    )
    assert upgraded.config.recurrent_readout_rank == 8
    mixer = upgraded.model.layers[1].tmix
    ids = torch.randint(3, 31, (2, 17))
    baseline = original(ids, use_cache=True)
    assert torch.equal(baseline.logits, upgraded(ids, use_cache=True).logits)
    mixer.recurrent_readout_b.normal_(std=0.3)
    result = upgraded(ids, use_cache=True)
    assert torch.equal(result.logits[:, :7], baseline.logits[:, :7])
    assert not torch.equal(result.logits[:, 7:], baseline.logits[:, 7:])
    for before, after in zip(
        baseline.cache.swa_states[1], result.cache.swa_states[1], strict=True,
    ):
        assert torch.equal(before, after)
    for field in ("conv_states", "recurrent_states"):
        before = getattr(baseline.cache.layers[1], field)
        after = getattr(result.cache.layers[1], field)
        assert before.keys() == after.keys()
        assert torch.equal(before[0], after[0])


@pytest.mark.parametrize("sharded", [False, True])
def test_gqa_frontend_loads_legacy_expanded_kv_heads(tmp_path, sharded):
    source_config = tiny_qwen("35b").config
    config = Qwen35RWKVConfig(
        source_config, keep_gdn=True, sliding_window_size=16,
        gqa_num_kv_heads=source_config.num_attention_heads,
    )
    model = Qwen35RWKVForCausalLM(config)
    mixer = model.model.layers[1].tmix
    assert mixer.num_kv_heads == mixer.num_heads > config.source_config["num_key_value_heads"]
    model.save_pretrained(tmp_path, max_shard_size="200KB" if sharded else "5GB")
    path = tmp_path / "config.json"
    config_dict = json.loads(path.read_text())
    del config_dict["gqa_num_kv_heads"]
    path.write_text(json.dumps(config_dict))

    restored, info = Qwen35RWKVForCausalLM.from_pretrained(tmp_path, output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"] and not info["mismatched_keys"]
    restored_mixer = restored.model.layers[1].tmix
    assert restored_mixer.num_kv_heads == mixer.num_kv_heads
    assert torch.equal(restored_mixer.k_proj.weight, mixer.k_proj.weight)
    assert torch.equal(restored_mixer.v_proj.weight, mixer.v_proj.weight)


def test_restore_source_gdn_precision_survives_reload(tmp_path):
    source = tiny_qwen("2b")
    gdn = source.model.layers[0].linear_attn
    with torch.no_grad():
        gdn.norm.weight.fill_(1.001)
    source.save_pretrained(tmp_path / "source")
    target, _ = convert_qwen35(source, keep_gdn=True)
    apply_mixed_precision(target).save_pretrained(tmp_path / "converted")
    teacher = load_source(
        tmp_path / "source", dtype=torch.bfloat16, preserve_gdn_precision=True,
    )
    target = _load_global_kl_target(
        tmp_path / "converted", teacher, "cpu", torch.bfloat16, restore_gdn=True,
    )
    assert target.model.layers[0].tmix is teacher.model.layers[0].linear_attn
    target.save_pretrained(tmp_path / "restored")
    restored = Qwen35RWKVForCausalLM.from_pretrained(tmp_path / "restored", dtype=None)
    mixer = restored.model.layers[0].tmix
    for name in ("A_log", "norm.weight"):
        actual = mixer.get_parameter(name)
        original = teacher.model.layers[0].linear_attn.get_parameter(name)
        assert actual.dtype == original.dtype == torch.float32
        assert torch.equal(actual, original)
    assert mixer.in_proj_qkv.weight.dtype == torch.bfloat16
    assert mixer.norm.weight[0].item() == pytest.approx(1.001)


@pytest.mark.parametrize("variant", ["27b", "35b"])
@pytest.mark.parametrize("sharded", [False, True])
def test_global_kl_loads_shared_frozen_weights(variant, sharded, tmp_path):
    torch.manual_seed(42)
    source = tiny_qwen(variant, tied=variant == "27b")
    target, _ = convert_qwen35(
        source, keep_gdn=True, gqa_qk_norm=True, gqa_rope=True, sliding_window_size=8,
    )
    saved = apply_mixed_precision(deepcopy(target))
    source.bfloat16()
    changed_moe = sharded and variant == "35b"
    with torch.no_grad():
        saved.model.norm.weight.add_(0.001)
        if changed_moe:
            saved.model.layers[0].mlp.shared_expert.up_proj.weight.add_(0.01)
    saved.save_pretrained(tmp_path, max_shard_size="200KB" if sharded else "5GB")
    assert (tmp_path / "model.safetensors.index.json").exists() == sharded

    before = {name: value.clone() for name, value in source.state_dict().items()}
    loaded = _load_global_kl_target(tmp_path, source, "cpu", torch.bfloat16)
    assert loaded.model.embed_tokens is source.model.embed_tokens
    assert loaded.lm_head is source.lm_head
    assert (loaded.lm_head.weight is loaded.model.embed_tokens.weight) == (variant == "27b")
    assert loaded.model.norm is not source.model.norm
    assert loaded.model.norm.weight.dtype == torch.float32
    for index, (layer, teacher) in enumerate(zip(loaded.model.layers, source.model.layers)):
        assert layer.input_layernorm is not teacher.input_layernorm
        assert layer.post_attention_layernorm is not teacher.post_attention_layernorm
        if index == 0 and changed_moe:
            assert layer.mlp is not teacher.mlp
            assert layer.mlp.experts.down_proj is teacher.mlp.experts.down_proj
        else:
            assert layer.mlp is teacher.mlp
    assert loaded.model.layers[0].tmix is source.model.layers[0].linear_attn
    for name, value in loaded.state_dict().items():
        torch.testing.assert_close(value, saved.state_dict()[name], rtol=0, atol=0)

    ids = torch.randint(3, 31, (4, 12))
    report = global_kl_polish(source, loaded, ids[:2], validation_ids=ids[2:], steps=1)
    assert math.isfinite(report["training_kl"][0])
    for name, value in source.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


@torch.no_grad()
def test_hybrid_audit_skips_native_gdn():
    source = tiny_qwen("2b")
    model, report = convert_qwen35(source, keep_gdn=True, mode="audit")
    assert model is None
    assert report["layers"][0] == {
        "index": 0, "source_tmix": "linear_attention", "retained": True,
    }
    assert report["layers"][1]["errors"][0]["stage"] == "audit"


def test_full_conversion_uses_cache_and_block_steps(tmp_path):
    torch.manual_seed(2)
    source = tiny_qwen("35b")
    ids = torch.tensor([[2, 4, 5, 6], [5, 8, 2, 1]])
    cache = LastLayerCache(tmp_path)
    initial, _ = convert_qwen35(source, calibration_ids=ids)
    trained, report = convert_qwen35(
        source,
        calibration_ids=ids,
        mode="full",
        offload_source_layers=True,
        cache=cache,
    )
    assert not torch.equal(
        initial.model.layers[1].tmix.o_proj.weight, trained.model.layers[1].tmix.o_proj.weight
    )
    assert cache.load_v_first().shape[-1] == 512
    assert report["layers"][1]["errors"][-1]["stage"] == "block"


@torch.no_grad()
def test_step3_uses_the_student_prefix_and_value_residual(monkeypatch):
    torch.manual_seed(22)
    source = tiny_qwen("2b")
    ids = torch.randint(3, 31, (6, 8))
    captured = {}
    original = GQA2RWKVSurgeon.step3_absorb_error

    def absorb(self, state, mixer, calibration, *, v_first, batch_size):
        captured.update(hidden=calibration, first=v_first)
        return original(self, state, mixer, calibration, v_first=v_first, batch_size=batch_size)

    monkeypatch.setattr(GQA2RWKVSurgeon, "step3_absorb_error", absorb)
    model, report = convert_qwen35(
        source, calibration_ids=ids, validation_fraction=1 / 3, math_calibration_sequences=3
    )
    hidden, first = model.model.layers[0](model.model.embed_tokens(ids[:3]))
    expected = model.model.layers[1].input_layernorm(hidden)
    torch.testing.assert_close(captured["hidden"], expected)
    torch.testing.assert_close(captured["first"], first)
    assert report["validation_sequences"] == 2
    assert report["math_calibration_sequences"] == 3


def test_load_packed_calibration_tokens(tmp_path):
    ids = torch.arange(20).reshape(4, 5)
    pt = tmp_path / "tokens.pt"
    safe = tmp_path / "tokens.safetensors"
    torch.save(ids, pt)
    save_file({"input_ids": ids}, safe)
    torch.testing.assert_close(_load_calibration_tokens(pt), ids)
    torch.testing.assert_close(_load_calibration_tokens(pt, count=2, length=3), ids[:2, :3])
    torch.testing.assert_close(_load_calibration_tokens(safe, count=2, length=3), ids[:2, :3])


def test_load_binary_calibration_tokens(tmp_path):
    path = tmp_path / "tokens.bin"
    ids = torch.arange(20).reshape(4, 5)
    ids[0, 0] = 2**32 - 1
    ids.numpy().astype(np.dtype("<u4")).tofile(path)
    metadata = path.with_suffix(".json")
    metadata.write_text(json.dumps({"rows": 4, "context": 5, "dtype": "<u4"}))

    mapped = _load_calibration_tokens(path)
    assert mapped.dtype == torch.uint32
    torch.testing.assert_close(mapped.long(), ids)
    sliced = _load_calibration_tokens(path, count=2, length=3)
    torch.testing.assert_close(sliced.long(), ids[:2, :3])

    packs = (sliced, ids[2:, :3])
    batches = [next(_training_batches(packs, 2, 42, rank=rank, world_size=2)) for rank in range(2)]
    order = torch.randperm(4, generator=torch.Generator().manual_seed(42))
    torch.testing.assert_close(torch.cat(batches), ids[order, :3])

    metadata.write_text(json.dumps({"rows": 3, "context": 5}))
    with pytest.raises(ValueError, match="metadata does not match"):
        _load_calibration_tokens(path)


def test_epoch_conversion_restores_layer_checkpoint_and_runs_global_kl(tmp_path, monkeypatch):
    torch.manual_seed(12)
    source = tiny_qwen("2b")
    ids = torch.randint(3, 31, (4, 6))
    config = DistillConfig(epochs=1, batch_size=2)
    options = dict(
        calibration_ids=ids,
        output_dir=tmp_path,
        mode="full",
        intra_config=config,
        block_config=config,
        math_calibration_sequences=2,
    )
    target, initial = convert_qwen35(source, **options)
    assert (tmp_path / "layers" / "layer_00.safetensors").is_file()
    assert initial["validation_sequences"] == 1
    assert initial["training_sequences"] == 3
    assert initial["math_calibration_sequences"] == 2
    assert all(error["stage"] != "intra_distill" for error in initial["layers"][0]["errors"])
    restored, resumed = convert_qwen35(source, **options, resume=True)
    assert json.dumps(initial, sort_keys=True) == json.dumps(resumed, sort_keys=True)
    torch.testing.assert_close(
        target(input_ids=ids, use_cache=False).logits,
        restored(input_ids=ids, use_cache=False).logits,
    )
    target.requires_grad_(False)
    shared_output_weights = target.lm_head.weight.detach().clone()
    frozen_mlp = target.model.layers[1].mlp.gate_proj.weight.detach().clone()
    long_ids = ids.repeat(1, 45)
    with torch.no_grad():
        teacher_layers, student_layers = [], []
        with source.model.norm.register_forward_pre_hook(
            lambda _, args: teacher_layers.append(args[0])
        ):
            teacher = source(input_ids=long_ids[-1:], use_cache=False, output_hidden_states=True)
        with target.model.norm.register_forward_pre_hook(
            lambda _, args: student_layers.append(args[0])
        ):
            student = target(input_ids=long_ids[-1:], use_cache=False, output_hidden_states=True)
        teacher_log = teacher.logits.log_softmax(-1)
        student_log = student.logits.log_softmax(-1)
        expected = (teacher_log.exp() * (teacher_log - student_log)).sum(-1)
        expected_nmse = sum(
            (actual - reference).square().mean() / reference.square().mean()
            for actual, reference in zip(
                (*student.hidden_states[1:-1], *student_layers),
                (*teacher.hidden_states[1:-1], *teacher_layers),
                strict=True,
            )
        ) / len(target.model.layers)

    def reject_synthetic_probe(*args, **kwargs):
        pytest.fail("Global KL called the GQA recall probe with its threshold disabled")

    gqa_gradients = []

    def capture_gqa_gradient(module, inputs, output):
        if torch.is_grad_enabled():
            output.register_hook(gqa_gradients.append)

    monkeypatch.setattr("examples.qwen3_5.convert._gqa_recall", reject_synthetic_probe)
    with target.model.layers[1].tmix.r_proj.register_forward_hook(capture_gqa_gradient):
        polish = global_kl_polish(
            source, target, long_ids[:-1, :256], validation_ids=long_ids[-1:], steps=2, lr=1e-5,
            min_gqa_recall=0.0,
        )
    assert polish["validation_kl_before"] == pytest.approx(expected.mean().item(), abs=1e-6)
    assert polish["validation_hidden_nmse_before"] == pytest.approx(expected_nmse.item(), abs=1e-6)
    bands = polish["validation_kl_before_by_position"]
    assert [(band["start"], band["end"]) for band in bands] == [
        (1, 67), (68, 135), (136, 202), (203, 270)
    ]
    for band in bands:
        expected_kl = expected[:, band["start"] - 1:band["end"]].mean().item()
        assert band["kl"] == pytest.approx(expected_kl, abs=1e-6)
    assert math.isfinite(polish["validation_kl_candidate"])
    assert polish["validation_kl_after"] <= polish["validation_kl_before"]
    assert len(polish["training_kl"]) == 2
    assert len(polish["training_hidden_nmse"]) == 2
    assert all(not parameter.requires_grad for parameter in target.parameters())
    assert len(gqa_gradients) == 2
    assert all(gradient.abs().max() > 0 for gradient in gqa_gradients)
    torch.testing.assert_close(target.lm_head.weight, shared_output_weights, rtol=0, atol=0)
    torch.testing.assert_close(
        target.model.layers[1].mlp.gate_proj.weight, frozen_mlp, rtol=0, atol=0
    )


def test_global_kl_initializes_gqa_spectrum_and_can_train_on_kl_alone():
    torch.manual_seed(42)
    source = tiny_qwen("2b")
    ids = torch.randint(3, 31, (4, 6))
    target, _ = convert_qwen35(source, calibration_ids=ids[:2])
    mixer = target.model.layers[1].tmix
    initial_weights = []

    def capture_initial_weights(module, inputs):
        if not initial_weights:
            initial_weights.append(mixer.w0.detach().clone())

    with target.model.register_forward_pre_hook(capture_initial_weights):
        result = global_kl_polish(
            source, target, ids[:2], validation_ids=ids[2:], steps=1, lr=1e-3,
            init_gqa_decay=True, decay_lr_scale=1.0, hidden_weight=0.0,
        )
    expected = torch.linspace(-7.5, -1.5, mixer.head_size).repeat(mixer.num_heads)
    torch.testing.assert_close(initial_weights[0].flatten(), expected)
    assert set(result["gqa_w0_before"]) == {1}
    assert result["validation_history"][0]["gqa_w0"][1]["changed_channels"] > 0
    assert result["training_hidden_nmse"] == []
    assert math.isfinite(result["validation_hidden_nmse_after"])


@pytest.mark.parametrize("variant", ["27b", "35b"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_global_kl_checkpointed_training_matches_eager(variant, device, monkeypatch):
    import transformers.modeling_utils as modeling_utils

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("FlashRWKV2 requires CUDA")
    torch.manual_seed(42)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    source = tiny_qwen(variant, layers=4).to(device, dtype=dtype)
    ids = torch.randint(3, 31, (2, 12))
    eager, _ = convert_qwen35(
        source, calibration_ids=ids, keep_gdn=True, gqa_qk_norm=True,
        gqa_rope=True, sliding_window_size=8, device=device,
    )
    checkpointed = deepcopy(eager)
    checkpoint_calls = 0
    checkpoint = modeling_utils.checkpoint

    def count_checkpoint(function, *args, **kwargs):
        nonlocal checkpoint_calls
        checkpoint_calls += 1
        assert kwargs["use_reentrant"] is False
        return checkpoint(function, *args, **kwargs)

    gradients = []
    step = torch.optim.AdamW.step

    def capture_gradients(optimizer, *args, **kwargs):
        gradients.append([
            None if p.grad is None else p.grad.clone()
            for group in optimizer.param_groups for p in group["params"]
        ])
        return step(optimizer, *args, **kwargs)

    def check_mode(module, *args):
        assert module.training == torch.is_grad_enabled()
        assert not source.training

    monkeypatch.setattr(modeling_utils, "checkpoint", count_checkpoint)
    monkeypatch.setattr(torch.optim.AdamW, "step", capture_gradients)
    options = dict(validation_ids=ids, steps=2, lr=5e-5, hidden_weight=0.01)
    if variant == "27b":
        options.update(recurrent_weight=0.1, recurrent_queries=2)
    ordinary = global_kl_polish(source, eager, ids, **options)
    assert checkpoint_calls == 0
    with checkpointed.model.register_forward_pre_hook(check_mode):
        replayed = global_kl_polish(
            source, checkpointed, ids, gradient_checkpointing=True, **options,
        )
    assert checkpoint_calls == 8
    assert not checkpointed.training and not checkpointed.is_activation_checkpointing
    assert any(grad is not None and grad.count_nonzero() for grad in gradients[-1])
    if device == "cuda":
        # BF16 rounding can amplify elementwise differences near zero after an update.
        for standard, replay in zip(gradients[:2], gradients[2:], strict=True):
            assert [g is None for g in replay] == [g is None for g in standard]
            expected = torch.cat([g.flatten() for g in standard if g is not None])
            actual = torch.cat([g.flatten() for g in replay if g is not None])
            assert (actual - expected).norm() <= 0.02 * expected.norm()
    else:
        torch.testing.assert_close(gradients[:2], gradients[2:], atol=1e-8, rtol=1e-5)
    assert replayed["validation_kl_after"] < replayed["validation_kl_before"]
    metric_tolerance = {"abs": 1e-5, "rel": 0.015} if device == "cuda" else {"abs": 1e-8}
    for name in ("training_kl", "training_hidden_nmse", "validation_kl_after"):
        assert replayed[name] == pytest.approx(ordinary[name], **metric_tolerance)
    if variant == "27b":
        assert replayed["training_far_nmse"] == pytest.approx(
            ordinary["training_far_nmse"], **metric_tolerance,
        )
        for step in replayed["validation_history"]:
            layers = step["validation_far_nmse_by_layer"]
            assert layers.keys() == {1, 3}
            assert step["validation_far_nmse"] == pytest.approx((layers[1] + layers[3]) / 2)


@pytest.mark.parametrize(
    ("chunk_size", "batch_size", "accum_steps"), [(1024, 4, 1), (7, 2, 2)],
)
def test_analytical_global_kl_matches_autograd(chunk_size, batch_size, accum_steps, monkeypatch):
    torch.manual_seed(42)
    source = tiny_qwen("2b", layers=1)
    ids = torch.randint(3, 31, (6, 6))
    target, _ = convert_qwen35(source, calibration_ids=ids[:2], keep_gdn=True)
    layer = target.model.layers[0]
    layer.tmix = deepcopy(layer.tmix).requires_grad_(True)
    head = torch.nn.Linear(source.config.hidden_size, source.config.vocab_size, bias=True)
    with torch.no_grad():
        head.weight.copy_(source.lm_head.weight)
    target.lm_head = head.requires_grad_(False)
    batch = next(_training_batches((ids[:4],), 4, 42, rank=0, world_size=1))
    with torch.no_grad():
        teacher_log = source(batch, use_cache=False).logits.flatten(0, 1).log_softmax(-1)
    student_log = target(batch, use_cache=False).logits.flatten(0, 1).log_softmax(-1)
    expected_kl = torch.nn.functional.kl_div(
        student_log, teacher_log, log_target=True, reduction="batchmean",
    )
    logit_weight = 0.7
    expected_grads = torch.autograd.grad(logit_weight * expected_kl, tuple(layer.tmix.parameters()))
    actual_grads = []
    step = torch.optim.AdamW.step

    def capture_gradients(optimizer, *args, **kwargs):
        actual_grads.append([
            param.grad.clone() for group in optimizer.param_groups for param in group["params"]
        ])
        return step(optimizer, *args, **kwargs)

    def check_head(*_):
        assert not torch.is_grad_enabled()

    monkeypatch.setattr(torch.optim.AdamW, "step", capture_gradients)
    with head.register_forward_pre_hook(check_head):
        result = global_kl_polish(
            source, target, ids[:4], validation_ids=ids[4:], steps=1, hidden_weight=0.0,
            logit_weight=logit_weight, logit_chunk_size=chunk_size, batch_size=batch_size,
            grad_accum_steps=accum_steps, gdn_lr_scale=0.05,
        )
    assert result["training_kl"] == pytest.approx([expected_kl.item()], abs=2e-8)
    assert len(actual_grads) == 1
    torch.testing.assert_close(actual_grads[0], list(expected_grads), atol=1e-8, rtol=2e-5)


@pytest.mark.parametrize(("variant", "selection"), [("2b", "all"), ("35b", "rwkv")])
def test_hybrid_global_kl_cmix_lora_merges_and_reloads(variant, selection, tmp_path):
    torch.manual_seed(42)
    source = tiny_qwen(variant)
    ids = torch.randint(3, 31, (6, 8))
    model, _ = convert_qwen35(source, calibration_ids=ids[:2], keep_gdn=True)
    gdn = model.model.layers[0].tmix
    assert gdn is source.model.layers[0].linear_attn
    before_gdn = {name: value.clone() for name, value in gdn.state_dict().items()}
    cmix = [
        layer.mlp.shared_expert if variant == "35b" else layer.mlp
        for layer in model.model.layers
    ]
    base = cmix[1].up_proj
    adapter = _CmixLoRALinear(base, 4, 2, torch.Generator().manual_seed(42))
    inputs = torch.randn(2, base.in_features)
    assert torch.equal(adapter(inputs), base(inputs))
    with torch.no_grad():
        assert torch.equal(adapter(inputs), base(inputs))
    assert adapter.lora_B.count_nonzero() == 0
    first = adapter.lora_A.detach().clone()
    grad_a, grad_b = torch.autograd.grad(adapter(inputs).sum(), (adapter.lora_A, adapter.lora_B))
    assert grad_a.count_nonzero() == 0 and grad_b.count_nonzero() > 0
    assert first.count_nonzero() > 0
    before_mlp = [
        {name: value.detach().clone() for name, value in mlp.state_dict().items()} for mlp in cmix
    ]
    train_gdn = selection == "all"
    if train_gdn:
        # Exercise both a shared module and a distinct module with a shared parameter.
        model.model.norm = copy(source.model.norm)
        assert model.model.norm.weight is source.model.norm.weight
    path = tmp_path / "global_kl_best.safetensors"
    model.requires_grad_(False)
    source_state = {name: value.clone() for name, value in source.state_dict().items()}
    model_keys = model.state_dict().keys()
    result = global_kl_polish(
        source, model, ids[2:5], validation_ids=ids[5:], steps=3, lr=5e-5,
        hidden_weight=float(selection == "rwkv"), cmix_lora_rank=4, cmix_lora_alpha=2,
        cmix_lora_lr_scale=4.0,
        cmix_lora_layers=selection, checkpoint=path, train_norms=train_gdn,
        gdn_lr_scale=0.05 if train_gdn else 0.0,
    )
    assert result["best_step"] > 0
    assert result["validation_kl_after"] < result["validation_kl_before"]
    assert not any(isinstance(module, _CmixLoRALinear) for module in model.modules())
    assert not any(parameter.requires_grad for parameter in model.parameters())
    torch.testing.assert_close(source.state_dict(), source_state, rtol=0, atol=0)
    saved = load_file(path)
    merged = model.state_dict()
    assert model_keys == merged.keys()
    trained_gdn = model.model.layers[0].tmix
    assert type(trained_gdn) is type(gdn)
    assert (trained_gdn is not gdn) == train_gdn
    assert result["gdn_lr_scale"] == (0.05 if train_gdn else 0.0)
    assert any(not torch.equal(trained_gdn.state_dict()[name], value)
               for name, value in before_gdn.items()) == train_gdn
    for name in before_gdn:
        key = f"model.layers.0.tmix.{name}"
        assert (key in saved) == train_gdn
        if train_gdn:
            torch.testing.assert_close(saved[key], merged[key], atol=0, rtol=0)
    if train_gdn:
        assert model.model.norm.weight is not source.model.norm.weight
        assert not torch.equal(model.model.norm.weight, source.model.norm.weight)
    for index, weights in enumerate(before_mlp):
        prefix = f"model.layers.{index}.mlp"
        if variant == "35b":
            prefix += ".shared_expert"
        for name in ("gate_proj.weight", "up_proj.weight", "down_proj.weight"):
            key = f"{prefix}.{name}"
            selected = train_gdn or index == 1
            assert (key in saved) == selected
            assert torch.equal(merged[key], weights[name]) != selected
            if selected:
                torch.testing.assert_close(saved[key], merged[key], atol=0, rtol=0)
    assert not any("lora_" in key for key in saved)
    model.save_pretrained(tmp_path)
    reloaded = Qwen35RWKVForCausalLM.from_pretrained(tmp_path)
    with torch.no_grad():
        expected = model(ids, use_cache=False).logits
        assert torch.equal(reloaded(ids, use_cache=False).logits, expected)


@pytest.mark.parametrize("hidden_weight", [0.0, 1.0])
def test_global_hidden_alignment_projects_logits_only_at_validation(hidden_weight):
    torch.manual_seed(42)
    source = tiny_qwen("2b")
    ids = torch.randint(3, 31, (4, 6))
    target, _ = convert_qwen35(source, calibration_ids=ids[:2])
    batch = next(_training_batches((ids[:2],), 2, 42, rank=0, world_size=1))
    with torch.no_grad():
        teacher = source.model(input_ids=batch, use_cache=False).last_hidden_state
        student = target.model(input_ids=batch, use_cache=False).last_hidden_state
        expected = (student - teacher).square().sum() / teacher.square().sum()

    projections = 0

    def count_projection(*_):
        nonlocal projections
        assert not torch.is_grad_enabled()
        projections += 1

    assert source.lm_head is target.lm_head
    with target.lm_head.register_forward_pre_hook(count_projection):
        result = global_kl_polish(
            source, target, ids[:2], validation_ids=ids[2:], steps=2, validation_interval=2,
            logit_weight=0.0, final_hidden_weight=1.0, hidden_weight=hidden_weight,
        )
    assert projections == 4
    assert result["training_kl"] == []
    assert result["training_final_hidden_nmse"][0] == pytest.approx(expected.item(), abs=1e-9)
    assert len(result["training_hidden_nmse"]) == (2 if hidden_weight else 0)
    assert math.isfinite(result["validation_history"][0]["kl"])
    assert math.isfinite(result["validation_history"][0]["hidden_nmse"])


@pytest.mark.parametrize("regression", [False, True])
def test_global_kl_stops_at_validation_check(regression):
    torch.manual_seed(42)
    source = tiny_qwen("2b", layers=1)
    ids = torch.randint(3, 31, (4, 6))
    target, _ = convert_qwen35(source, calibration_ids=ids[:2])
    baseline_weights = torch.nn.utils.parameters_to_vector(target.parameters()).detach().clone()
    validation_calls = 0

    def regress_validation(module, inputs, output):
        nonlocal validation_calls
        if regression and not torch.is_grad_enabled():
            validation_calls += 1
            if validation_calls > 1:
                output.last_hidden_state.mul_(100)

    with target.model.register_forward_hook(regress_validation):
        result = global_kl_polish(
            source, target, ids[:2], validation_ids=ids[2:], steps=4, validation_interval=1,
            abort_on_regression=regression, target_validation_kl=None if regression else 0.15,
        )
    assert len(result["training_kl"]) == 1
    if regression:
        assert result["stop_reason"] == "validation_regression"
        assert result["validation_kl_candidate"] > result["validation_kl_before"]
        assert result["best_step"] == 0
        torch.testing.assert_close(
            torch.nn.utils.parameters_to_vector(target.parameters()), baseline_weights,
        )
    else:
        assert result["stop_reason"] == "validation_target"
        assert result["validation_kl_after"] < 0.15


def test_global_kl_freezes_bank_0_recall_in_widened_hybrid():
    torch.manual_seed(42)
    source = tiny_qwen("2b")
    ids = torch.randint(3, 31, (8, 8))
    width = source.model.layers[1].self_attn.o_proj.in_features
    target, _ = convert_qwen35(
        source, calibration_ids=ids[:2], keep_gdn=True, gqa_tmix_hidden_size=2 * width,
    )
    mixer = target.model.layers[1].tmix
    before = {name: value.clone() for name, value in mixer.state_dict().items()}
    result = global_kl_polish(
        source, target, ids[2:6], validation_ids=ids[6:], steps=3, lr=5e-5,
        validation_interval=1, gqa_decay_lr_scale=1.0, hidden_weight=0.0, freeze_gqa_recall=True,
    )
    assert result["best_step"] > 0
    after = mixer.state_dict()
    for name in ("x_w", "x_g", "w1", "a1", "g1"):
        torch.testing.assert_close(after[name], before[name], atol=0, rtol=0)
    for names, dim, split in (
        (("r_proj.weight", "k_proj.weight", "g_norm.weight", "g_norm.bias"), 0, width),
        (("w0", "a0", "k_k", "k_a", "w2", "a2", "g2"), -1, width),
        (("r_k",), 0, width // mixer.head_size),
    ):
        for name in names:
            old_bank_0, old_bank_1 = before[name].split(split, dim=dim)
            bank_0, bank_1 = after[name].split(split, dim=dim)
            torch.testing.assert_close(bank_0, old_bank_0, atol=0, rtol=0)
            assert not torch.equal(bank_1, old_bank_1), name
    assert not torch.equal(after["v_proj.weight"][:width], before["v_proj.weight"][:width])
    assert not torch.equal(after["o_proj.weight"][:, :width], before["o_proj.weight"][:, :width])


@pytest.mark.parametrize("prefix", ["recall_", "bank_0_recall_"])
def test_global_kl_rejects_recall_regression_above_threshold(prefix, monkeypatch):
    torch.manual_seed(42)
    source = tiny_qwen("2b")
    ids = torch.randint(3, 31, (4, 6))
    bank_width = source.model.layers[1].self_attn.o_proj.in_features
    target, _ = convert_qwen35(
        source, calibration_ids=ids[:2], keep_gdn=True, gqa_tmix_hidden_size=2 * bank_width,
    )
    key = f"{prefix}1024_hit_at_1"
    recalls = iter([0.95, 0.9])

    def recall(mixer, *, bank_width):
        assert mixer is target.model.layers[1].tmix
        assert bank_width == source.model.layers[1].self_attn.o_proj.in_features
        return {"recall_1024_hit_at_1": 1.0, key: next(recalls)}

    monkeypatch.setattr("examples.qwen3_5.convert._gqa_recall", recall)
    result = global_kl_polish(
        source, target, ids[:2], validation_ids=ids[2:], steps=1, min_gqa_recall=0.85,
    )
    assert result["best_step"] == 0
    assert result["recall_failures"] == {1: "recall regressed against the pre-polish model"}


@torch.no_grad()
def test_sampled_salience_teacher_matches_handoff_order():
    torch.manual_seed(71)
    config = tiny_qwen("2b").config
    config.num_attention_heads, config.num_key_value_heads = 4, 2
    source = Qwen3_5ForCausalLM(config)
    student = Qwen35RWKVForCausalLM(Qwen35RWKVConfig(
        config, keep_gdn=True, gqa_qk_norm=True, gqa_rope=True,
        sliding_window_size=16, attention_sink_size=4, recurrent_on_eviction=True,
        heavy_hitter_slots=8, dual_recurrent_state=True,
    ))
    mixer = student.model.layers[1].tmix
    attention = source.model.layers[1].self_attn
    hidden = torch.randn(2, 81, 256)
    positions = torch.arange(81)
    queries = torch.tensor([[28, 39, 64, 77], [31, 50, 63, 80]])
    frontend = mixer._frontend_inputs(hidden, positions[None], None, return_salience=True)
    trace = frontend[-1].trace
    salient = trace.mask(queries)
    assert (salient.sum(-1) == 8).all()
    assert not torch.equal(salient[:, 0], salient[:, 1])
    targets = _sampled_far_targets(
        attention, source.model.rotary_emb, hidden, queries, 16, 4,
        positive=True, salient_mask=salient,
    )
    q, k, *_ = _parts(attention, hidden, source.model.rotary_emb)[-4:]
    rows = torch.arange(2)[:, None]
    scores = (q.transpose(1, 2)[rows, queries].transpose(1, 2) @ k.mT) * attention.scaling
    handed = trace.writes[..., 28:] - 24
    written = torch.zeros_like(scores, dtype=torch.bool)
    indices = handed.repeat_interleave(2, 1).unsqueeze(2).expand(-1, -1, 4, -1)
    valid = positions[28:] <= queries[:, None, :, None]
    written.scatter_(-1, indices, valid.expand_as(indices))
    exact = (positions <= queries[:, None, :, None]) & ~written
    far = scores.masked_fill(~written, -torch.inf)
    log_z = scores.masked_fill(~exact, -torch.inf).logsumexp(-1)
    torch.testing.assert_close(targets.log_z_l, log_z.transpose(1, 2))
    torch.testing.assert_close(targets.log_z_f, far.logsumexp(-1).transpose(1, 2))
    torch.testing.assert_close(targets.far_probs, far.softmax(-1))
    torch.testing.assert_close(targets.far_mass, (targets.log_z_f - targets.log_z_l).sigmoid())


@pytest.mark.parametrize("sink", [0, 3])
def test_sampled_far_targets_match_full_sequence_attention(sink):
    torch.manual_seed(12)
    source = tiny_qwen("27b")
    attn = source.model.layers[1].self_attn
    rotary = source.model.rotary_emb
    window, length = 5, 27
    hidden = torch.randn(2, length, source.config.hidden_size, requires_grad=True)
    positions = torch.arange(length)
    start = window + sink
    generator = torch.Generator().manual_seed(76)
    queries = _far_query_positions(hidden, start, 5, generator)
    assert torch.equal(queries, _far_query_positions(hidden, start, 5, generator.manual_seed(76)))
    assert not torch.equal(queries, _far_query_positions(hidden, start, 5, generator))
    assert (queries >= start).all() and (queries < length).all() and (queries.diff() > 0).all()
    grid = _far_query_positions(hidden, start, 5)
    assert torch.equal(grid[0], grid[1]) and grid[0, [0, -1]].tolist() == [start, length - 1]
    assert torch.equal(_far_query_positions(hidden, start, 256)[0], positions[start:])
    full, local = _sampled_far_targets(attn, rotary, hidden, queries, window, sink)
    assert not full.requires_grad and not local.requires_grad
    targets = _sampled_far_targets(attn, rotary, hidden, queries, window, sink, positive=True)
    torch.testing.assert_close(targets.full, full)
    torch.testing.assert_close(targets.local, local)
    causal = torch.ones(length, length, dtype=torch.bool).tril()
    recent = causal.triu(1 - window)
    recent[:, :sink] = causal[:, :sink]
    q, k, _, _ = _parts(attn, hidden, rotary)[-4:]
    scores = (q @ k.mT) * attn.scaling
    rows = torch.arange(2)[:, None]
    far_scores = scores.masked_fill(~(causal & ~recent), -torch.inf)
    log_l = scores.masked_fill(~recent, -torch.inf).logsumexp(-1)
    torch.testing.assert_close(targets.log_z_l, log_l.transpose(1, 2)[rows, queries])
    log_f = far_scores.logsumexp(-1).transpose(1, 2)[rows, queries]
    torch.testing.assert_close(targets.log_z_f, log_f)
    probs = far_scores.transpose(1, 2)[rows, queries].transpose(1, 2).softmax(-1)
    torch.testing.assert_close(targets.far_probs, probs)
    mass = scores.masked_fill(~causal, -torch.inf).softmax(-1).masked_fill(recent, 0).sum(-1)
    torch.testing.assert_close(targets.far_mass, mass.transpose(1, 2)[rows, queries])
    for actual, valid in ((full, causal), (local, recent)):
        mask = torch.zeros(length, length).masked_fill(~valid, -torch.inf)
        expected = attn(hidden, rotary(hidden, positions[None]), mask[None, None])[0]
        torch.testing.assert_close(actual, expected[torch.arange(2)[:, None], queries])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("slots", [0, 8])
def test_dual_recurrent_state_cli_attach_calibrate_and_checkpointed_global_kl(
    tmp_path, monkeypatch, slots,
):
    torch.manual_seed(42)
    source = tiny_qwen("2b").to("cuda", torch.bfloat16)
    source.config.max_position_embeddings = 2048
    ids = torch.randint(3, 31, (3, 1104), device="cuda")
    previous, output = tmp_path / "previous", tmp_path / "upgraded"
    original, _ = convert_qwen35(
        source, calibration_ids=ids[:, :8], output_dir=previous, keep_gdn=True,
        gqa_qk_norm=True, gqa_rope=True, sliding_window_size=1024, attention_sink_size=4,
        recurrent_on_eviction=True, recurrent_shortcut=False, recurrent_router_stats=True,
        recurrent_readout_rank=8, recurrent_write_gate=True, dual_recurrent_state=bool(slots),
    )
    assert original.config.dual_recurrent_state == bool(slots)
    assert "heavy_hitter_slots" not in original.config.gqa_frontend_kwargs()
    # Rebuild non-persistent RoPE frequencies on the same device for both loads.
    single = _load_global_kl_target(previous, source, "cuda", torch.bfloat16)
    upgraded = _load_global_kl_target(
        previous, source, "cuda", torch.bfloat16, dual_recurrent_state=True,
    )
    with torch.no_grad():
        x = torch.randn(1, 1104, 256, device="cuda", dtype=torch.bfloat16)
        baseline = single.model.layers[1].tmix(x)[0]
        uncalibrated = upgraded.model.layers[1].tmix(x)[0]
        assert torch.equal(uncalibrated[:, :1028], baseline[:, :1028])
        assert (uncalibrated.float() - baseline.float()).norm() < 0.001 * baseline.float().norm()
    tokens = tmp_path / "tokens.pt"
    torch.save(ids.cpu(), tokens)
    monkeypatch.setattr(convert, "load_source", lambda *args, **kwargs: source)
    tokenizer = SimpleNamespace(save_pretrained=lambda path: None)
    monkeypatch.setattr(convert.AutoTokenizer, "from_pretrained", lambda _: tokenizer)
    attach = (
        ["--heavy-hitter-slots", str(slots), "--calibrate-kernel-state"] if slots
        else ["--dual-recurrent-state"]
    )
    monkeypatch.setattr(sys, "argv", [
        "convert", "tiny", str(output), "--global-kl-from", str(previous),
        *attach, "--kernel-state-calibration-seqs", "2",
        "--calibration-tokens", str(tokens), "--global-kl-steps", "1",
        "--global-kl-gradient-checkpointing",
        "--global-kl-projection-lr-scale", "0", "--global-kl-kernel-aux-weight", "0.2",
        "--global-kl-recurrent-weight", "0.1", "--global-kl-recurrent-queries", "24",
    ])
    gradients = {}
    calibrated = {}

    def train(teacher, student, *args, **kwargs):
        mixer = student.model.layers[1].tmix
        if slots:
            assert set(mixer.state_dict()) == set(original.model.layers[1].tmix.state_dict())
        with torch.no_grad():
            means = []
            for doc in ids[:2].split(1):
                hidden, _ = student.model.layers[0](student.model.embed_tokens(doc))
                x = student.model.layers[1].input_layernorm(hidden)
                positions = torch.arange(doc.size(1), device=doc.device)[None]
                frontend = mixer._frontend_inputs(x, positions, None, return_salience=True)
                keys = frontend[4][:, 4:-1024]
                if slots:
                    salient = frontend[-1].trace.mask(positions[:, -1:])
                    keys = keys[:, ~salient[0, 0, 0, 4:-1024]]
                means.append(keys.float().mean((0, 1)))
            torch.testing.assert_close(mixer.kernel_state_mu_k, torch.stack(means).mean(0))
            assert mixer.kernel_state_p.std() > 0.1
            assert (mixer.kernel_state_res_logit > -10).all()
        with ExitStack() as stack:
            for name, p in mixer.named_parameters():
                stack.enter_context(p.register_hook(
                    lambda grad, key=name: gradients.update({key: grad.detach().clone()})
                ))
            result = global_kl_polish(teacher, student, *args, **kwargs)
        calibrated.update(mixer.state_dict())
        return result

    monkeypatch.setattr(convert, "global_kl_polish", train)
    convert.main()
    for name in ("recurrent_write_gate.weight", "w2", "a2"):
        assert gradients[name].isfinite().all() and gradients[name].norm() > 0
    for name in (
        "kernel_state_mu_k", "kernel_state_p", "kernel_state_wq", "kernel_state_mass.weight_out",
        "kernel_state_content.weight_out", "kernel_state_res.weight_out", "kernel_state_res_logit",
    ):
        assert gradients[name].isfinite().all() and gradients[name].norm() > 0
    report = json.loads((output / "surgery_report.json").read_text())
    calibration = report["kernel_state_calibration"]["1"]
    assert calibration["logz_mae_after"] < calibration["logz_mae_before"]
    result = report["global_kl"]
    assert result["training_pos_aux"][0] > 0
    [step] = result["validation_history"]
    assert step["validation_pos_logz_mae_by_layer"] == {"1": step["validation_pos_logz_mae"]}
    assert math.isfinite(step["validation_far_nmse"])
    restored = Qwen35RWKVForCausalLM.from_pretrained(output).cuda()
    assert restored.config.gqa_frontend_kwargs()["dual_recurrent_state"]
    assert restored.config.heavy_hitter_slots == slots
    mixer = restored.model.layers[1].tmix
    torch.testing.assert_close(mixer.state_dict(), calibrated, atol=0, rtol=0)
    for name, param in mixer.named_parameters():
        if name.startswith("kernel_state_"):
            assert param.dtype == torch.float32
    resumed = _load_global_kl_target(output, source, "cuda", torch.bfloat16)
    resumed_state = resumed.model.layers[1].tmix.state_dict()
    torch.testing.assert_close(resumed_state, calibrated, atol=0, rtol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_global_kl_checkpointed_far_gradients(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("FlashRWKV2 requires CUDA")
    torch.manual_seed(43)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    source = tiny_qwen("27b").to(device, dtype=dtype)
    ids = torch.randint(3, 31, (2, 22))
    target, _ = convert_qwen35(
        source, calibration_ids=ids[:, :8], keep_gdn=True, gqa_qk_norm=True, gqa_rope=True,
        sliding_window_size=6, attention_sink_size=2, recurrent_agqa_rank=8, recurrent_q_rank=8,
        recurrent_readout_rank=8, recurrent_write_gate=True, recurrent_router_stats=True,
        recurrent_on_eviction=True, recurrent_shortcut=False,
    )
    layer = target.model.layers[1]
    mixer = layer.tmix
    with torch.no_grad():
        # Make both the student input and the native projection differ from the teacher.
        layer.input_layernorm.weight.add_(0.1)
        mixer.o_proj.weight.mul_(0.9)
        mixer.recurrent_router.bias.fill_(-1)
    batch = next(_training_batches((ids,), 2, 42, rank=0, world_size=1)).to(device)
    captured = []
    with mixer.register_forward_hook(lambda _, args, out: captured.append((args[0], out[0]))):
        target.model(batch, use_cache=False)
    [(hidden, prediction)] = captured
    queries = _far_query_positions(batch, 8, 256)
    full, local = _sampled_far_targets(
        source.model.layers[1].self_attn, source.model.rotary_emb, hidden, queries, 6, 2,
    )
    loss = (prediction[:, 8:].float() - full.float()).square().sum()
    loss = loss / (full.float() - local.float()).square().sum().clamp_min(1e-8)
    params = (
        mixer.recurrent_q_up, mixer.recurrent_k_up.weight, mixer.recurrent_v_up.weight,
        mixer.recurrent_write_gate.weight, mixer.recurrent_readout_b, mixer.recurrent_router.weight,
        mixer.recurrent_router_stats,
    )
    expected = torch.autograd.grad(0.3 * loss, params)
    actual = {}
    with ExitStack() as hooks:
        for param in params:
            # Keep the raw gradient before the optimizer clips its FP32 buffer in place.
            hooks.enter_context(param.register_hook(
                lambda grad, p=param: actual.update({p: grad.detach().clone()})
            ))
        report = global_kl_polish(
            source, target, ids, validation_ids=ids, steps=1, gradient_checkpointing=True,
            recurrent_weight=0.3, logit_weight=0.0, hidden_weight=0.0, projection_lr_scale=0.0,
            min_gqa_recall=None,
        )
    for param, ref in zip(params, expected, strict=True):
        grad = actual[param]
        assert grad.isfinite().all() and grad.count_nonzero()
        if dtype == torch.bfloat16:
            # Check each adapter separately across BF16 recurrent kernel reductions.
            assert (grad - ref).norm() <= 0.02 * ref.norm()
        else:
            torch.testing.assert_close(grad, ref, atol=1e-7, rtol=1e-4)
    assert report["training_far_nmse"] == pytest.approx([loss.item()], rel=1e-5)
    assert report["validation_far_nmse_before"] == pytest.approx(loss.item(), rel=1e-5)
    [step] = report["validation_history"]
    assert step["validation_far_nmse_by_layer"] == {1: step["validation_far_nmse"]}
    assert report["recall_before"][1] and report["recall_after"][1]
    assert not report["recall_failures"]


@pytest.mark.parametrize("recall, accepted", [(0.9375, True), (0.875, False)])
def test_global_kl_frontend_trains_only_tmix_with_recall_floor(recall, accepted, monkeypatch):
    torch.manual_seed(42)
    source = tiny_qwen("2b")
    ids = torch.randint(3, 31, (4, 16))
    target, _ = convert_qwen35(
        source, calibration_ids=ids[:2], keep_gdn=True,
        gqa_qk_norm=True, gqa_rope=True, sliding_window_size=8, attention_sink_size=2,
    )
    mixer = target.model.layers[1].tmix
    mixer_params = {param for name, param in mixer.named_parameters() if name != "g2"}
    before = {name: param.detach().clone() for name, param in target.named_parameters()}
    recalls = iter([1.0, recall])

    def measure_recall(attn, *, bank_width):
        assert attn is mixer
        assert bank_width == source.model.layers[1].self_attn.o_proj.in_features
        return {"recall_512_hit_at_1": 0.875, "recall_1024_hit_at_1": next(recalls)}

    def check_trainable_parameters(*_):
        if torch.is_grad_enabled():
            assert {param for param in target.parameters() if param.requires_grad} == mixer_params

    monkeypatch.setattr("examples.qwen3_5.convert._gqa_recall", measure_recall)
    with target.model.register_forward_pre_hook(check_trainable_parameters):
        result = global_kl_polish(
            source, target, ids[:2], validation_ids=ids[:2], steps=1, lr=3e-6,
            hidden_weight=0.0, min_gqa_recall=0.90,
        )
    assert result["validation_history"][0]["frontend_recall_at_1024"] == {1: recall}
    assert result["accepted"] == accepted
    assert bool(result["recall_failures"]) != accepted
    for name, param in target.named_parameters():
        if param not in mixer_params:
            assert torch.equal(param, before[name]), name
    if accepted:
        for name in ("q_norm.weight", "k_norm.weight", "recurrent_router.weight", "r_proj.weight"):
            assert not torch.equal(mixer.get_parameter(name), before[f"model.layers.1.tmix.{name}"])


def test_global_kl_frontend_native_weights_use_projection_lr_scale(monkeypatch):
    torch.manual_seed(42)
    source = tiny_qwen("27b")
    with torch.no_grad():
        source.model.layers[1].self_attn.k_proj.weight.mul_(0.1)
        source.model.layers[1].self_attn.v_proj.weight.mul_(0.1)
    ids = torch.randint(3, 31, (4, 16))
    target, _ = convert_qwen35(
        source, calibration_ids=ids[:2], keep_gdn=True,
        gqa_qk_norm=True, gqa_rope=True, sliding_window_size=8, attention_sink_size=2,
        recurrent_agqa_rank=8, recurrent_q_rank=8, recurrent_write_gate=True,
        recurrent_router_stats=True,
    )
    mixer = target.model.layers[1].tmix
    before = {name: param.detach().clone() for name, param in mixer.named_parameters()}
    monkeypatch.setattr(
        "examples.qwen3_5.convert._gqa_recall", lambda *_, **__: {"recall_1024_hit_at_1": 1.0},
    )
    frozen = {
        "g1", "g2", "q_norm.weight", "k_norm.weight", "r_proj.weight", "k_proj.weight",
        "v_proj.weight", "o_proj.weight", "x_r", "x_k", "x_v", "x_g", "w0", "w1", "w2",
    }
    optimizer_counts = []
    original_step = torch.optim.AdamW.step

    def check_optimizer(optimizer, *args, **kwargs):
        assert all(group["lr"] > 0 for group in optimizer.param_groups)
        optimizer_counts.append(sum(len(group["params"]) for group in optimizer.param_groups))
        result = original_step(optimizer, *args, **kwargs)
        assert 0 < len(optimizer.state) <= optimizer_counts[-1]
        return result

    def check_frozen(*_):
        if torch.is_grad_enabled():
            assert {name for name, p in mixer.named_parameters() if not p.requires_grad} == frozen

    monkeypatch.setattr(torch.optim.AdamW, "step", check_optimizer)
    with target.model.register_forward_pre_hook(check_frozen):
        result = global_kl_polish(
            source, target, ids[:2], validation_ids=ids[:2], steps=1, lr=1e-3,
            projection_lr_scale=0.0, gqa_decay_lr_scale=0.0, hidden_weight=0.0, min_gqa_recall=0.90,
        )
    assert result["accepted"]
    assert optimizer_counts == [len(before) - len(frozen)]
    for name in frozen:
        assert torch.equal(mixer.get_parameter(name), before[name]), name
    for name in (
        "recurrent_router.weight", "recurrent_k_up.weight", "recurrent_v_up.weight",
        "recurrent_q_up",
        "recurrent_write_gate.weight", "recurrent_write_gate.bias", "recurrent_router_stats",
    ):
        assert not torch.equal(mixer.get_parameter(name), before[name]), name


def _distributed_worker(rank, rendezvous):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    source = tiny_qwen("2b")
    ids = torch.randint(3, 31, (7, 6))
    target, _ = convert_qwen35(source, calibration_ids=ids[:2], keep_gdn=True)
    dist.init_process_group(
        "gloo", init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=30)
    )
    try:
        polish = global_kl_polish(
            source, target, ids[:4], validation_ids=ids[4:], steps=2, validation_interval=1,
            lr=5e-5, cmix_lora_rank=4, batch_size=1, grad_accum_steps=2,
        )
        assert polish["world_size"] == 2
        assert polish["validation_sequences"] == 3
        assert polish["best_step"] > 0
        weights = torch.nn.utils.parameters_to_vector(target.model.layers[1].parameters())
        assert isinstance(target.model.layers[1].mlp.gate_proj, torch.nn.Linear)
        replicas = [torch.empty_like(weights) for _ in range(2)]
        dist.all_gather(replicas, weights)
        torch.testing.assert_close(replicas[0], replicas[1], rtol=0, atol=0)

        def predict(requests):
            return [(rank, request.args[0]) for request in requests]

        wrapper = SimpleNamespace(
            loglikelihood=predict, loglikelihood_rolling=predict, generate_until=predict
        )
        requests = [SimpleNamespace(args=(index,)) for index in (0, 1, 0, 2, 3)]
        results = _evaluate_distributed(
            wrapper, lambda dispatch: {"results": dispatch("loglikelihood", requests)}
        )
        if rank == 0:
            assert results["results"] == [(0, 0), (1, 1), (0, 0), (0, 2), (1, 3)]
            assert results["workers"][0]["requests_per_rank"] == [3, 2]
    finally:
        dist.destroy_process_group()


def test_distributed_kl_and_eval_dispatch(tmp_path):
    torch.multiprocessing.spawn(
        _distributed_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2
    )


def _distributed_conversion_worker(rank, rendezvous, output):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    source = tiny_qwen("2b", layers=4)
    # The first two rows give each rank the same objective as the first serial step.
    ids = torch.randint(3, 31, (3, 6)).repeat_interleave(torch.tensor([2, 2, 1]), dim=0)
    options = dict(
        calibration_ids=ids, mode="full", keep_gdn=True, intra_steps=0,
        math_calibration_sequences=3, validation_fraction=0.2, block_steps=1,
        block_config=DistillConfig(batch_size=1, lr=1e-4),
    )
    serial, serial_report = convert_qwen35(source, **options)
    dist.init_process_group(
        "gloo", init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=60),
    )
    try:
        def assert_primary(function):
            def checked(*args, **kwargs):
                assert rank == 0
                return function(*args, **kwargs)
            return checked

        with pytest.MonkeyPatch.context() as patch:
            import examples.qwen3_5.convert as conversion

            patch.setattr(
                conversion, "_save_conversion", assert_primary(conversion._save_conversion),
            )
            patch.setattr(conversion, "_save_layer", assert_primary(conversion._save_layer))
            for name in ("step1_math_init", "step3_absorb_error"):
                patch.setattr(GQA2RWKVSurgeon, name, assert_primary(getattr(GQA2RWKVSurgeon, name)))
            model, report = convert_qwen35(source, **options, output_dir=output)
        replicas = [None, None]
        dist.all_gather_object(replicas, report)
        assert replicas[0] == replicas[1]
        assert report["validation_kl"] == pytest.approx(serial_report["validation_kl"], abs=1e-7), (
            report["validation_kl"], serial_report["validation_kl"],
        )
        for index in (1, 3):
            assert report["layers"][index]["errors"][-3]["stage"] == "block_distill"
            assert report["layers"][index]["errors"][-3]["metrics"]["steps"] == 1
            for distributed_error, serial_error in zip(
                report["layers"][index]["errors"][-2:],
                serial_report["layers"][index]["errors"][-2:],
                strict=True,
            ):
                assert distributed_error["metrics"] == pytest.approx(
                    serial_error["metrics"], abs=2e-5,
                ), (distributed_error, serial_error)

        for name, value in model.state_dict().items():
            weights = [torch.empty_like(value) for _ in range(2)]
            dist.all_gather(weights, value.contiguous())
            torch.testing.assert_close(weights[0], weights[1], rtol=0, atol=0, msg=name)
            torch.testing.assert_close(value, serial.state_dict()[name], atol=2e-5, rtol=2e-4)

        if rank == 0:
            restored = Qwen35RWKVForCausalLM.from_pretrained(output).eval()
            for name, value in restored.state_dict().items():
                torch.testing.assert_close(value, model.state_dict()[name], rtol=0, atol=0)
            with torch.no_grad():
                torch.testing.assert_close(
                    restored(ids, use_cache=False).logits, serial(ids, use_cache=False).logits,
                    atol=2e-5, rtol=2e-4,
                )
    finally:
        dist.destroy_process_group()


def test_distributed_hybrid_conversion(tmp_path):
    torch.multiprocessing.spawn(
        _distributed_conversion_worker,
        args=((tmp_path / "convert-rendezvous").as_uri(), tmp_path / "checkpoint"), nprocs=2,
    )


def test_sampled_benchmarks_pair_questions_and_compute_macro_average():
    tasks = {"task_b": SimpleNamespace(eval_docs=range(6)),
             "task_a": SimpleNamespace(eval_docs=range(6))}
    plan = _suite_samples(tasks, 5, 42)
    assert sum(map(len, plan.values())) == 5
    assert plan == _suite_samples(dict(reversed(list(tasks.items()))), 5, 42)
    assert sum(map(len, _suite_samples(tasks, 500, 42).values())) == 12
    for size in (0, None):
        assert _suite_samples(tasks, size, 42) == {name: list(range(6)) for name in tasks}
    with pytest.raises(ValueError, match="nonnegative"):
        _suite_samples(tasks, -1, 42)
    before = {"MMLU": {"score": 0.5, "count": 1, "documents": {"task_a": {"0": "hash"}}}}
    after = {"MMLU": before["MMLU"] | {"score": 0.48}}
    results = compare_benchmarks(before, after)
    assert results["MMLU"]["absolute_gap"] == pytest.approx(0.02)
    assert results["Macro average"]["relative_gap"] == pytest.approx(0.04)
    after["MMLU"]["documents"] = {"task_a": {"1": "other"}}
    with pytest.raises(ValueError, match="different MMLU questions"):
        compare_benchmarks(before, after)
    samples = {"humaneval": [
        {"doc_id": 0, "doc_hash": "hash", "filter": "create_test", "pass@1": 1.0}
    ]}
    scores = _benchmark_scores({"samples": samples}, {"HumanEval": {"humaneval": [0]}})
    assert scores["HumanEval"]["score"] == 1.0


def test_bucketed_rwkv_prefill_preserves_padded_generation():
    source = tiny_qwen("2b", layers=1)
    model, _ = convert_qwen35(source)
    context = torch.tensor([[4, 6, 3], [0, 0, 5], [0, 6, 7]])
    mask = context.ne(0)
    expected = model.generate(context, attention_mask=mask, max_new_tokens=3)
    cache = _flash_prefill(model, context, mask)
    suffix = model.generate(context[:, -1:], cache=cache, attention_mask=mask, max_new_tokens=3)
    torch.testing.assert_close(expected[:, -3:], suffix[:, -3:])


@pytest.mark.parametrize("preserve_gdn_precision", [False, True])
def test_audit_and_load_local_teacher(tmp_path, preserve_gdn_precision):
    config = Qwen3_5Config(
        text_config=tiny_qwen("2b").config,
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "out_hidden_size": 256,
            "num_position_embeddings": 16,
        },
    )
    source = Qwen3_5ForConditionalGeneration(config)
    source.save_pretrained(tmp_path)
    loaded, info = load_source(
        tmp_path, preserve_gdn_precision=preserve_gdn_precision, output_loading_info=True,
    )
    assert not info["missing_keys"]
    for key, tensor in source.model.language_model.state_dict().items():
        torch.testing.assert_close(loaded.model.state_dict()[key], tensor)
    target, report = convert_qwen35(loaded, mode="audit", output_dir=tmp_path)
    assert target is None
    assert "D12_canonical" in report["layers"][0]["errors"][0]["metrics"]
    assert "E5_decay" in report["layers"][1]["errors"][0]["metrics"]
    assert PRESETS["qwen3_5-27b"].gdn_value_heads == 48
    assert PRESETS["qwen3_5-35b-a3b"].num_experts == 256


class TextTokenizer:
    bos_token_id = 1
    eos_token_id = 2

    def encode(self, text, **kwargs):
        return [ord(character) % 29 + 3 for character in text]


def test_uncheatable_sliding_window_and_report(tmp_path):
    source = tiny_qwen("2b", layers=1)
    source.lm_head.weight.data.zero_()
    path = tmp_path / "local.jsonl"
    path.write_text(json.dumps({"content": "aébcdef", "category": "news"}) + "\n")
    report = run_uncheatable_eval(
        source,
        TextTokenizer(),
        path,
        context_length=4,
        stride=2,
    )
    assert report["news"]["tokens"] == 7
    assert report["news"]["bytes"] == 8
    assert report["news"]["nll"] == pytest.approx(7 * math.log(32))
    comparison = compare_eval_reports(report, report, tmp_path)
    assert comparison["metrics"]["news/bits_per_byte"]["delta"] == 0
    assert "news/compression_rate" in (tmp_path / "eval_comparison.md").read_text()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlashRWKV2 requires CUDA")
@pytest.mark.parametrize("wkv_mode", ["fp32io16", "fp16"])
# The pinned FlashRWKV2 backward kernel still calls TileLang's deprecated T.symbolic.
@pytest.mark.filterwarnings(
    r"ignore:T\.symbolic.*is deprecated:DeprecationWarning:tilelang\.utils\.deprecated"
)
@torch.no_grad()
def test_cuda_flashrwkv2_cache(wkv_mode):
    torch.manual_seed(13)
    source = tiny_qwen("35b").to("cuda", dtype=torch.bfloat16)
    ids = torch.tensor([[3, 4, 5, 6]], device="cuda")
    model, _ = convert_qwen35(source, calibration_ids=ids, wkv_mode=wkv_mode)
    full = model(ids, use_cache=False).logits
    prefix = model(ids[:, :2], use_cache=True)
    suffix = model(ids[:, 2:], cache=prefix.cache, use_cache=True)
    shift, state, _ = suffix.cache.layer_states(0, model.model.embed_tokens(ids), training=False)
    assert shift.shape[-1] == source.config.hidden_size
    assert state.shape[-3:] == (source.config.linear_num_value_heads, 128, 128)
    assert state.dtype == (torch.float16 if wkv_mode == "fp16" else torch.float32)
    _, gqa_state, _ = suffix.cache.layer_states(1, model.model.embed_tokens(ids), training=False)
    assert gqa_state.shape[-3:] == (source.config.num_attention_heads, 256, 256)
    assert gqa_state.dtype == state.dtype
    hidden = model.model.embed_tokens(ids)
    first = None
    for layer in model.model.layers:
        inputs = layer.input_layernorm(hidden)
        reference, _, _, _ = rwkv_reference(layer.tmix, inputs, first)
        flash, value = layer(hidden, first)
        residual = hidden + reference
        expected = residual + layer.mlp(layer.post_attention_layernorm(residual))
        torch.testing.assert_close(flash.float(), expected.float(), atol=0.025, rtol=0.12)
        hidden, first = flash, value
    torch.testing.assert_close(suffix.logits.float(), full[:, 2:].float(), atol=0.035, rtol=0.15)
    if wkv_mode == "fp32io16":
        with torch.enable_grad():
            loss = model(ids, use_cache=False).logits.float().square().mean()
            gradients = torch.autograd.grad(loss, model.model.layers[0].tmix.w1)[0]
        assert torch.isfinite(gradients).all() and gradients.abs().max() > 0


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("sharded", [False, True])
def test_mixed_precision_checkpoint_and_cache(device, sharded, tmp_path):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("FlashRWKV2 requires CUDA")
    torch.manual_seed(47)
    config = Qwen35RWKVConfig(tiny_qwen("2b").config, keep_gdn=True)
    ids = torch.tensor([[3, 4, 5, 6]], device=device)
    model = apply_mixed_precision(Qwen35RWKVForCausalLM(config).to(device))
    mixer = model.model.layers[1].tmix
    with torch.no_grad():
        mixer.w0.fill_(-4.001)
    model.save_pretrained(tmp_path, max_shard_size="200KB" if sharded else "5GB")
    load_options = (
        {"device_map": {"": device}, "low_cpu_mem_usage": True} if device == "cuda" else {}
    )
    restored = apply_mixed_precision(
        Qwen35RWKVForCausalLM.from_pretrained(tmp_path, dtype=None, **load_options),
    )
    assert restored.device == model.device
    for name, tensor in model.state_dict().items():
        assert restored.state_dict()[name].dtype == tensor.dtype, name
    restored_mixer = restored.model.layers[1].tmix
    assert all(
        parameter.dtype == torch.float32 for parameter in
        (restored_mixer.w0, restored_mixer.w1, restored_mixer.x_r, restored_mixer.r_scale,
         restored_mixer.g_norm.weight, restored_mixer.r_k, restored.model.norm.weight)
    )
    assert restored_mixer.r_proj.weight.dtype == restored_mixer.g1.dtype == torch.bfloat16
    torch.testing.assert_close(restored_mixer.w0, mixer.w0, rtol=0, atol=0)
    if device == "cuda":
        loss = restored(ids, use_cache=False).logits.float().square().mean()
        grads = torch.autograd.grad(loss, (restored_mixer.w0, restored_mixer.r_proj.weight))
        assert all(grad.isfinite().all() and grad.abs().max() > 0 for grad in grads)
        assert grads[0].dtype == torch.float32 and grads[1].dtype == torch.bfloat16
        with torch.no_grad():
            full = restored(ids, use_cache=False).logits
            prefix = restored(ids[:, :2], use_cache=True)
            cached = restored(ids[:, 2:], cache=prefix.cache, use_cache=True).logits
        torch.testing.assert_close(cached.float(), full[:, 2:].float(), atol=0.035, rtol=0.15)


def test_evaluation_dispatches_to_standard_lm_eval(monkeypatch, tmp_path):
    from examples.qwen3_5.eval import evaluate_qwen35

    lm_eval = ModuleType("lm_eval")
    huggingface = ModuleType("lm_eval.models.huggingface")
    calls = []

    def hflm(**kwargs):
        calls.append(kwargs)
        return kwargs["pretrained"]

    def simple_evaluate(*, model, tasks, num_fewshot, limit, **kwargs):
        assert tasks == ["hellaswag"] and num_fewshot == 3 and limit == 2
        assert kwargs == {"apply_chat_template": False, "fewshot_as_multiturn": False}
        return {"results": {"hellaswag": {"acc,none": model}}}

    lm_eval.simple_evaluate = simple_evaluate
    huggingface.HFLM = hflm
    monkeypatch.setitem(sys.modules, "lm_eval", lm_eval)
    monkeypatch.setitem(sys.modules, "lm_eval.models.huggingface", huggingface)
    comparison = evaluate_qwen35(
        0.75, 0.5, tasks=["hellaswag"], num_fewshot=3, limit=2, output_dir=tmp_path
    )
    assert [call["pretrained"] for call in calls] == [0.75, 0.5]
    assert all("max_length" not in call for call in calls)
    assert comparison["metrics"]["lm_eval/hellaswag/acc,none"]["delta"] == -0.25


@pytest.mark.parametrize(
    ("chat", "thinking", "delimiter", "budget", "gen_kwargs", "expected_kwargs"),
    [
        (False, False, None, None, "temperature=0.6", "temperature=0.6"),
        (True, False, None, 32, {"max_gen_toks": 16}, {"max_gen_toks": 32}),
        (True, True, None, 32, "do_sample=True", {"do_sample": True, "max_gen_toks": 32}),
        (True, True, "<end>", None, {"do_sample": True}, {"do_sample": True}),
    ],
)
def test_evaluation_uses_native_likelihood_and_generation(
    monkeypatch, chat, thinking, delimiter, budget, gen_kwargs, expected_kwargs,
):
    mc_tasks = ("mmlu", "leaderboard_mmlu_pro", "ceval-valid")
    gen_task = "gsm8k_cot_zeroshot" if chat else "gsm8k_cot"
    code_task = "humaneval_instruct" if chat else "humaneval"
    calls = []

    class TaskManager:
        def load(self, names):
            name, = names
            return {"tasks": {name: SimpleNamespace(name=name, eval_docs=range(3))}}

    def hflm(**options):
        return options

    def simple_evaluate(*, model, tasks, samples, apply_chat_template, fewshot_as_multiturn,
                        **options):
        names = tuple(task.name for task in tasks)
        calls.append(names)
        chat_group = chat and names != mc_tasks
        thinking_group = chat_group and thinking and names == (gen_task,)
        assert apply_chat_template is fewshot_as_multiturn is chat_group
        assert options["num_fewshot"] == (0 if chat_group else None)
        assert model["max_length"] == 64 and model["device"] == "cpu"
        assert model["batch_size"] == (4 if chat_group else 2)
        if chat_group:
            assert model["enable_thinking"] is thinking_group
            assert model["think_end_token"] == (
                (delimiter or "</think>") if thinking_group else None
            )
        else:
            assert "enable_thinking" not in model and "think_end_token" not in model
        if chat_group and thinking and not thinking_group:
            assert options["gen_kwargs"] == {
                "max_gen_toks": min(budget, 2048) if budget is not None else 2048,
            }
        elif gen_task in names:
            assert options["gen_kwargs"] == expected_kwargs
        else:
            assert "gen_kwargs" not in options
        assert samples == {name: [0, 1, 2] for name in names}
        return {
            "results": {name: {"score": 0.75} for name in names},
            "samples": {
                name: [
                    {"doc_id": doc, "doc_hash": str(doc), "filter": "none", "acc": 0.75}
                    if name in mc_tasks else
                    {"doc_id": doc, "doc_hash": str(doc),
                     "filter": "create_test", "pass@1": 0.75}
                    if name == code_task else
                    {"doc_id": doc, "doc_hash": str(doc),
                     "filter": "flexible-extract", "exact_match": 0.75}
                    for doc in indices
                ]
                for name, indices in samples.items()
            },
        }

    def parse_gen_kwargs(value):
        assert value == "do_sample=True"
        return {"do_sample": True}

    for name, attrs in {
        "lm_eval": {"simple_evaluate": simple_evaluate},
        "lm_eval.models.huggingface": {"HFLM": hflm},
        "lm_eval.tasks": {"TaskManager": TaskManager},
        "lm_eval.utils": {"simple_parse_args_string": parse_gen_kwargs},
    }.items():
        module = ModuleType(name)
        vars(module).update(attrs)
        monkeypatch.setitem(sys.modules, name, module)

    suites = ("MMLU", "MMLU-Pro", "C-Eval", "GSM8K", "HumanEval")
    result = run_lm_eval(
        "checkpoint", benchmarks=suites, samples_per_suite=0, device="cpu", max_length=64,
        batch_size=2, gen_batch_size=4,
        apply_chat_template=chat, fewshot_as_multiturn=chat, enable_thinking=thinking,
        think_end_token=delimiter, max_gen_toks=budget, gen_kwargs=gen_kwargs,
    )
    expected_calls = (
        [mc_tasks, (code_task,), (gen_task,)] if (chat and thinking)
        else [mc_tasks, (gen_task, code_task)] if chat
        else [(*mc_tasks, gen_task, code_task)]
    )
    assert calls == expected_calls
    assert set(result["results"]) == set(result["samples"]) == {*mc_tasks, gen_task, code_task}
    assert result["benchmarks"].keys() == set(suites)
    assert all(score["count"] == 3 and score["score"] == 0.75
               for score in result["benchmarks"].values())


def test_evaluation_requires_room_for_prompt_and_generation():
    with pytest.raises(ValueError, match="max_length must be greater than max_gen_toks"):
        run_lm_eval("checkpoint", max_length=4096, max_gen_toks=4096)
    with pytest.raises(ValueError, match="max_gen_toks must be positive"):
        run_lm_eval("checkpoint", max_gen_toks=0)


def test_eval_reports_compare_across_batch_sizes():
    benchmark = {"score": 1.0, "count": 1, "documents": {"mmlu": {"0": "hash"}}}
    source = {
        "benchmarks": {"MMLU": benchmark},
        "evaluation": {"samples_per_suite": 0, "wall_seconds": 120},
    }
    converted = source | {
        "evaluation": {"samples_per_suite": 0, "batch_size": 2, "workers": [], "wall_seconds": 60},
    }
    result = compare_eval_reports(source, converted)
    assert result["benchmarks"]["MMLU"]["absolute_gap"] == 0


def test_eval_reports_require_matching_chat_fewshot(monkeypatch):
    score = {"score": 1.0, "count": 1, "documents": {"gsm8k": {"0": "hash"}}}
    monkeypatch.setattr(
        "examples.qwen3_5.eval.run_lm_eval",
        lambda *args, **kwargs: {"results": {}, "benchmarks": {"GSM8K": score}},
    )
    options = {"benchmarks": ["GSM8K"], "apply_chat_template": True}
    converted = _measure_model(None, None, **options)
    assert converted["evaluation"]["chat_num_fewshot"] == 0
    explicit = _measure_model(None, None, num_fewshot=4, **options)
    assert explicit["evaluation"]["chat_num_fewshot"] == 4
    native = _measure_model(None, None, benchmarks=["GSM8K"])
    assert "chat_num_fewshot" not in native["evaluation"]

    # Both reports used the default. Only the effective chat count differs.
    source = deepcopy(converted)
    del source["evaluation"]["chat_num_fewshot"]
    with pytest.raises(ValueError, match="different benchmark settings"):
        compare_eval_reports(source, converted)
    source["evaluation"]["chat_num_fewshot"] = 4
    with pytest.raises(ValueError, match="different benchmark settings"):
        compare_eval_reports(source, converted)


_SCRIPTS = Path(__file__).resolve().parents[1] / "examples/qwen3_5/scripts"
_CONVERT_CMD = [
    "bash", _SCRIPTS / "convert_qwen35.sh", "--source", "/src", "--output", "/out",
    "--train-tokens", "/train.bin", "--val-tokens", "/val.bin",
]
_EVAL_CMD = ["bash", _SCRIPTS / "eval_qwen35.sh", "--source", "/src", "--output", "/eval"]
_ALL_SUITES = ["MMLU", "MMLU-Pro", "GSM8K", "MATH-500", "HumanEval", "MBPP"]


def _dry_run(command, model, *args):
    output = subprocess.check_output(
        [*command, "--model", model, "--dry-run", *args], text=True, timeout=10,
    )
    return [shlex.split(line) for line in output.splitlines()]


@pytest.mark.parametrize(
    ("model", "global_batch", "batch_size", "grad_ckpt", "steps", "interval", "heavy_hitter_slots"),
    [
        ("2b", 16, 2, False, 300, 150, 384),
        ("35b-a3b", 8, 1, True, 120, 60, 1536),
        ("27b", 8, 1, True, 50, 50, 384),
    ],
)
def test_conversion_launch_script(
    model, global_batch, batch_size, grad_ckpt, steps, interval, heavy_hitter_slots,
):
    init, distill, link = _dry_run(_CONVERT_CMD, model)
    assert init[:8] == [
        "uv", "run", "--no-sync", "python", "-m", "examples.qwen3_5.convert",
        "/src", "/out/init",
    ]
    for flag, value in {
        "--mode": "init_only", "--device": "cuda:0",
        "--sliding-window-size": "1024", "--attention-sink-size": "4",
        "--recurrent-agqa-rank": "128", "--recurrent-q-rank": "128",
        "--recurrent-readout-rank": "32", "--heavy-hitter-slots": str(heavy_hitter_slots),
        "--calibration-tokens": "/train.bin", "--calibration-count": "32",
        "--context-length": "4096", "--math-calibration-sequences": "32",
        "--min-gqa-recall": "0.9",
    }.items():
        assert init[init.index(flag) + 1] == value
    assert {
        "--keep-gdn", "--gqa-qk-norm", "--gqa-rope", "--recurrent-write-gate",
        "--recurrent-on-eviction", "--recurrent-router-stats", "--dual-recurrent-state",
        "--no-recurrent-rope", "--no-recurrent-shortcut",
    } <= set(init)
    assert "--calibrate-kernel-state" not in init

    assert distill[:10] == [
        "uv", "run", "--no-sync", "torchrun", "--nproc_per_node=8", "--master_port=29501",
        "-m", "examples.qwen3_5.convert", "/src", "/out/distill-8k",
    ]
    assert {"--keep-gdn", "--calibrate-kernel-state"} <= set(distill)
    assert ("--global-kl-gradient-checkpointing" in distill) is grad_ckpt
    for flag, value in {
        "--global-kl-from": "/out/init",
        "--kernel-state-calibration-seqs": "32",
        "--device": "cuda",
        "--calibration-tokens": "/train.bin",
        "--context-length": "8192",
        "--global-kl-validation-tokens": "/val.bin",
        "--global-kl-validation-context-length": "8192",
        "--global-kl-steps": str(steps),
        "--global-kl-validation-interval": str(interval),
        "--global-kl-first-validation-step": str(interval),
        "--global-kl-batch-size": str(batch_size),
        "--global-kl-grad-accum-steps": str(global_batch // (8 * batch_size)),
        "--global-kl-lr": "1.5e-3",
        "--global-kl-projection-lr-scale": "0.0",
        "--global-kl-decay-lr-scale": "0.075",
        "--global-kl-gqa-decay-lr-scale": "0.3",
        "--global-kl-gdn-lr-scale": "0.0",
        "--global-kl-hidden-weight": "0.25",
        "--global-kl-recurrent-weight": "0.25",
        "--global-kl-kernel-aux-weight": "0.25",
        "--global-kl-logit-chunk-size": "1024",
        "--min-gqa-recall": "0.9",
    }.items():
        assert distill[distill.index(flag) + 1] == value
    assert link == ["ln", "-sfnT", "distill-8k", "/out/final"]
    assert _dry_run(_CONVERT_CMD, model, "--stage", "distill") == [distill, link]


def test_conversion_launch_stage_overrides():
    init, = _dry_run(
        _CONVERT_CMD, "35b-a3b", "--stage", "init", "--init-device", "cuda:3",
        "--heavy-hitter-slots", "256",
    )
    assert init[init.index("--device") + 1] == "cuda:3"
    assert init[init.index("--heavy-hitter-slots") + 1] == "256"

    distill, link = _dry_run(
        _CONVERT_CMD, "27b", "--stage", "distill", "--from", "/custom checkpoint",
        "--nproc", "2", "--master-port", "29502",
    )
    assert distill[4:6] == ["--nproc_per_node=2", "--master_port=29502"]
    assert distill[distill.index("--global-kl-from") + 1] == "/custom checkpoint"
    assert distill[distill.index("--global-kl-grad-accum-steps") + 1] == "4"
    assert "--calibrate-kernel-state" in distill
    assert distill[distill.index("--kernel-state-calibration-seqs") + 1] == "32"
    assert link == ["ln", "-sfnT", "distill-8k", "/out/final"]


@pytest.mark.parametrize("mode", [None, "--thinking", "--no-thinking", "--chat"])
@pytest.mark.parametrize(
    ("model", "batch_size", "gen_batch_size"),
    [("2b", "16", "128"), ("35b-a3b", "4", "32"), ("27b", "4", "16")],
)
def test_eval_launch_script(model, batch_size, gen_batch_size, mode):
    thinking = mode in (None, "--thinking")
    cmd, = _dry_run(_EVAL_CMD, model, "--converted", "/conv", *([mode] if mode else []))
    assert cmd[:11] == [
        "uv", "run", "--no-sync", "torchrun", "--nproc_per_node=8", "--master_port=29511",
        "-m", "examples.qwen3_5.eval", "/src", "/conv", "/eval",
    ]
    assert {"--apply-chat-template", "--confirm-run-code"} <= set(cmd)
    assert "--num-fewshot" not in cmd
    for flag, value in {
        "--batch-size": batch_size, "--gen-batch-size": gen_batch_size, "--samples-per-suite": "0",
        "--context-length": "20480" if thinking else "8192",
        "--max-gen-toks": "16384" if thinking else "2048",
    }.items():
        assert cmd[cmd.index(flag) + 1] == value
    assert cmd[cmd.index("--benchmarks") + 1 : cmd.index("--samples-per-suite")] == _ALL_SUITES
    if thinking:
        assert "--enable-thinking" in cmd
        assert cmd[cmd.index("--gen-kwargs") + 1] == (
            "do_sample=True,temperature=0.6,top_p=0.95,top_k=20,repetition_penalty=1.05"
        )
    else:
        assert "--no-enable-thinking" in cmd and "--gen-kwargs" not in cmd


@pytest.mark.parametrize(
    ("spec", "suites"),
    [
        ("all", _ALL_SUITES),
        ("math", ["GSM8K", "MATH-500"]),
        ("mc-code", ["MMLU", "MMLU-Pro", "HumanEval", "MBPP"]),
        ("MATH-500", ["MATH-500"]),
        ("GSM8K,MATH-500", ["GSM8K", "MATH-500"]),
        ("MMLU-Pro,MMLU", ["MMLU-Pro", "MMLU"]),
        ("HumanEval", ["HumanEval"]),
        ("MBPP,GSM8K", ["MBPP", "GSM8K"]),
    ],
)
def test_eval_launch_suites(spec, suites):
    cmd, = _dry_run(_EVAL_CMD, "2b", "--source-only", "--suites", spec, "--nproc", "1")
    assert cmd[3:9] == ["python", "-m", "examples.qwen3_5.eval", "/src", "/src", "/eval"]
    assert "--source-only" in cmd and "--apply-chat-template" in cmd
    assert cmd[cmd.index("--benchmarks") + 1 : cmd.index("--samples-per-suite")] == suites
    assert ("--confirm-run-code" in cmd) == bool({"HumanEval", "MBPP"}.intersection(suites))


def test_eval_launch_overrides():
    cmd, = _dry_run(
        _EVAL_CMD, "35b-a3b", "--converted", "/conv", "--source-report", "/source_eval.json",
        "--nproc", "4", "--master-port", "29512", "--batch-size", "3", "--gen-batch-size", "5",
        "--samples", "10", "--context-length", "4096", "--max-gen-toks", "512",
        "--gen-kwargs", "do_sample=True,temperature=0.2",
    )
    assert cmd[4:6] == ["--nproc_per_node=4", "--master_port=29512"]
    for flag, value in {
        "--source-report": "/source_eval.json", "--batch-size": "3", "--gen-batch-size": "5",
        "--samples-per-suite": "10", "--context-length": "4096", "--max-gen-toks": "512",
        "--gen-kwargs": "do_sample=True,temperature=0.2",
    }.items():
        assert cmd[cmd.index(flag) + 1] == value


@pytest.mark.parametrize(
    ("command", "args", "error"),
    [
        (_CONVERT_CMD, ["--stage", "polish"], "invalid --stage"),
        (_CONVERT_CMD, ["--skip-polish"], "Unknown argument"),
        (_CONVERT_CMD, ["--agqa-rank", "64"], "Unknown argument"),
        (_CONVERT_CMD, ["--from", "/other"], "--from requires --stage distill"),
        (_CONVERT_CMD, ["--nproc", "3"], "must be divisible"),
        (_EVAL_CMD, ["--source-only", "--suites", "GSM8K,unknown"], "unknown suite"),
        (_EVAL_CMD, ["--source-only", "--suites", "C-Eval"], "unknown suite"),
        (_EVAL_CMD, ["--source-only", "--suites", ""], "invalid --suites"),
        (_EVAL_CMD, ["--source-only", "--suites", "MMLU,"], "invalid --suites"),
    ],
)
def test_launch_rejects_invalid_options(command, args, error):
    result = subprocess.run(
        [*command, "--model", "2b", "--dry-run", *args], text=True, capture_output=True, timeout=10,
    )
    assert result.returncode == 2
    assert error in result.stderr and not result.stdout


@pytest.mark.parametrize(
    ("script", "missing"),
    [
        ("convert", "--source"), ("convert", "--train-tokens"), ("convert", "--val-tokens"),
        ("eval", "--source"), ("eval", "--converted"), ("eval", "--source-report"),
    ],
)
def test_launch_rejects_missing_inputs(tmp_path, script, missing):
    inputs = {"--source": tmp_path}
    if script == "convert":
        inputs.update({"--train-tokens": __file__, "--val-tokens": __file__})
    else:
        inputs.update({"--converted": tmp_path, "--source-report": __file__})
    inputs[missing] = tmp_path / "missing"
    cmd = ["bash", _SCRIPTS / f"{script}_qwen35.sh", "--model", "2b", "--output", tmp_path]
    for flag, path in inputs.items():
        cmd.extend([flag, path])
    result = subprocess.run(cmd, text=True, capture_output=True, timeout=10)
    assert result.returncode == 2
    assert str(inputs[missing]) in result.stderr


def test_assign_optimizer_owners_balances_memory_and_keeps_group_zero_on_rank_zero():
    from examples.qwen3_5.convert import _assign_optimizer_owners

    small = torch.nn.Parameter(torch.empty(64))
    big = [torch.nn.Parameter(torch.empty(1024, 1024)) for _ in range(16)]
    params = [big[0], small, *big[1:]]
    groups = [{"params": [small], "lr": 1e-4}, {"params": big, "lr": 1e-5}]
    owners = _assign_optimizer_owners(params, groups, world_size=8)
    assert owners[1] == 0
    loads = [0] * 8
    for param, owner in zip(params, owners, strict=True):
        loads[owner] += param.numel()
    assert max(loads) - min(loads) == small.numel()
    assert _assign_optimizer_owners(params, groups, world_size=1) == [0] * len(params)
