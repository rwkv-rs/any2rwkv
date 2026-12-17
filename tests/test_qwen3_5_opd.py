import asyncio
import json
import math
import sys
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock
from weakref import ref

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from torch.nn import functional as F
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast

pytest.importorskip("skyrl")
pytest.importorskip("erwkv")

from erwkv.envs import registration as erwkv  # noqa: E402
from skyrl.backends.skyrl_train.training_batch import TrainingInputBatch  # noqa: E402
from skyrl.backends.skyrl_train.utils.ppo_utils import AdvantageEstimatorRegistry  # noqa: E402
from skyrl.backends.skyrl_train.workers.model_wrapper import HFModelWrapper  # noqa: E402
from skyrl.train.dataset.preprocess import (  # noqa: E402
    convert_prompts_responses_to_batch_tensors,
)
from skyrl.train.generators.base import TRAINING_PHASE_TRAIN  # noqa: E402
from skyrl.train.generators.skyrl_gym_generator import SkyRLGymGenerator  # noqa: E402
from skyrl.train.generators.utils import prepare_generator_input  # noqa: E402
from skyrl.train.utils import deadline, validate_cfg  # noqa: E402
from skyrl_gym.envs import registration as gym  # noqa: E402
from skyrl_gym.envs.base_text_env import BaseTextEnv  # noqa: E402
from test_qwen3_5_example import tiny_qwen  # noqa: E402

from any2rwkv.tmix.base import HybridFrontendRwkvAttention  # noqa: E402
from any2rwkv.utils.eval import STANDARD_BENCHMARKS, compare_eval_reports  # noqa: E402
from examples.qwen3_5 import modeling, opd  # noqa: E402
from examples.qwen3_5.modeling import (  # noqa: E402
    Qwen35RWKVCache,
    Qwen35RWKVConfig,
    Qwen35RWKVForCausalLM,
)
from examples.qwen3_5.opd import (  # noqa: E402
    Qwen35OnPolicyDistillationExp,
    Qwen35OnPolicyDistillationTrainer,
    Qwen35RWKVInferenceEngine,
    _OPDRwkvPolicyWorker,
    _OPDWorkerDispatch,
    build_opd_config,
    check_downstream_gate,
    compute_no_op_advantage,
    prepare_opd_parquet,
    register_erwkv_envs,
)


@pytest.fixture
def student():
    torch.manual_seed(42)
    config = Qwen35RWKVConfig(tiny_qwen("2b").config, keep_gdn=True)
    model = Qwen35RWKVForCausalLM(config).eval()
    model.model.layers[1].tmix.r_scale.fill_(1.0001)
    return model


def _hybrid_student(source, *, eviction=False, **kwargs):
    config = Qwen35RWKVConfig(
        source.config, keep_gdn=True, preserve_native_gdn_precision=True,
        gqa_qk_norm=True, gqa_rope=True, gqa_local_window=8, gqa_sink_tokens=4,
        gqa_far_agqa_rank=8, gqa_far_eviction_only=eviction,
        gqa_far_rope=not eviction, gqa_far_shortcut=not eviction, **kwargs,
    )
    model = Qwen35RWKVForCausalLM(config)
    model.model.embed_tokens = source.model.embed_tokens
    model.lm_head = source.lm_head
    for layer, original in zip(model.model.layers, source.model.layers, strict=True):
        layer.mlp = original.mlp
    model.model.layers[0].tmix = source.model.layers[0].linear_attn
    return model.eval()


def _make_tokenizer(words, chat_template, *, eos_token="<eos>", **kwargs):
    vocab = words + [f"t{index}" for index in range(len(words), 32)]
    backend = Tokenizer(WordLevel(dict(zip(vocab, range(32), strict=True)), unk_token="<unk>"))
    backend.pre_tokenizer = WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token=eos_token,
        chat_template=chat_template,
        **kwargs,
    )


@pytest.fixture
def tokenizer():
    return _make_tokenizer(
        ["<pad>", "<unk>", "<eos>", "user", "assistant", "question"],
        (
            "{% for m in messages %}{{ m.role }} {{ m.content }} {% endfor %}"
            "{% if add_generation_prompt %}assistant{% endif %}"
        ),
    )


def test_erwkv_registration_lifecycle(monkeypatch):
    monkeypatch.setattr(gym, "registry", gym.registry.copy())
    selectors = ["gsm8k", "mmlu"]
    specs = {selector: erwkv.spec(selector) for selector in selectors}
    with pytest.raises(ValueError, match="already registered"):
        register_erwkv_envs(["gsm8k"], replace=False)
    register_erwkv_envs(selectors)
    register_erwkv_envs(selectors, replace=False)

    messages = [{"role": "user", "content": "Choose the correct answer."}]
    for selector, tool, arguments, answer in [
        ("gsm8k", "submit_answer", {"answer": "42"}, "42"),
        ("mmlu", "submit_choice", {"choice": "B"}, "B"),
    ]:
        extras = {"reward_spec": {"method": "rule", "ground_truth": answer}, "extra_info": {}}
        payload = json.dumps({"name": tool, "arguments": arguments})
        action = f"<think>Reasoning</think><tool_call>{payload}</tool_call>"
        with gym.make(selector, extras=extras) as env:
            assert isinstance(env, BaseTextEnv)
            assert env.init(messages)[0] == messages
            result = env.step(action)
            assert result["done"] and result["reward"] == 1.0
            assert result["metadata"]["submitted_answer"] == answer
        assert erwkv.spec(selector) is specs[selector]
        assert not isinstance(erwkv.make(selector, extras=extras), BaseTextEnv)


@torch.no_grad()
def _expected_logprobs(model, prompt, continuation):
    ids = torch.tensor([prompt + continuation])
    logits = model(ids, use_cache=False).logits[:, len(prompt) - 1 : -1].float()
    return logits.log_softmax(-1)[0, torch.arange(len(continuation)), continuation]


def test_recurrent_generation_and_weight_sync(student, tokenizer, tmp_path):
    student.save_pretrained(tmp_path, max_shard_size="500KB")
    engine = Qwen35RWKVInferenceEngine(student, tokenizer)
    prompts = [[3, 5, 4], [7], [9, 10, 11], [3, 8]]
    options = {"temperature": 0.6, "top_p": 0.9, "top_k": 1, "max_tokens": 4, "ignore_eos": True}

    async def exercise():
        result = await engine.generate({"prompt_token_ids": prompts, "sampling_params": options})
        assert result["stop_reasons"] == ["length"] * len(prompts)
        assert [len(ids) for ids in result["response_ids"]] == [4] * len(prompts)
        assert result["responses"] == tokenizer.batch_decode(
            result["response_ids"], skip_special_tokens=True
        )
        for prompt, generated, logprobs in zip(
            prompts, result["response_ids"], result["response_logprobs"], strict=True
        ):
            torch.testing.assert_close(
                torch.tensor(logprobs),
                _expected_logprobs(student, prompt, generated),
                rtol=0,
                atol=1e-4,
            )

        messages = [{"role": "user", "content": "question"}]
        assert (
            tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True, return_dict=False
            )
            == prompts[0]
        )
        stop = result["response_ids"][0][0]
        stopped = await engine.generate(
            {
                "prompts": [messages],
                "sampling_params": options | {"stop_token_ids": [stop]},
            }
        )
        assert stopped["stop_reasons"] == ["stop"]
        assert stopped["response_ids"] == [[stop]]
        eos = await engine.generate(
            {
                "prompt_token_ids": [prompts[0]],
                "sampling_params": options | {"eos_token_id": [stop], "ignore_eos": False},
            }
        )
        assert eos == stopped

        await engine.sleep()
        state = {name: value.clone() for name, value in student.state_dict().items()}
        state["model.embed_tokens.weight"].zero_()
        state["lm_head.weight"].zero_()
        await engine.update_named_weights({"state_dict": state})
        await engine.wake_up()
        changed = await engine.generate({"prompt_token_ids": prompts, "sampling_params": options})
        assert changed["response_logprobs"][0] == pytest.approx([-math.log(32)] * 4)
        assert changed["response_logprobs"] != result["response_logprobs"]

        await engine.update_named_weights({"checkpoint_path": tmp_path})
        restored = await engine.generate({"prompt_token_ids": prompts, "sampling_params": options})
        assert restored == result

    asyncio.run(exercise())


@torch.no_grad()
def test_salience_rollout_cache_rows():
    model = _hybrid_student(
        tiny_qwen("27b"), eviction=True, gqa_far_positive_bank=True, gqa_far_salience_slots=8,
    )
    prefix = model(torch.randint(3, 31, (2, 28)), use_cache=True).cache
    cache = Qwen35RWKVCache(model.config)
    cache.copy_frontend_rows(prefix, torch.tensor([2, 0]), 3)
    state = cache.frontend_states[1]
    assert (state.sal_pos[1] == -1).all() and (state.sal_score[1] == -1).all()
    for copied, original in zip(state, prefix.frontend_states[1], strict=True):
        assert torch.equal(copied[[2, 0]], original)
    cache.batch_repeat_interleave(2)
    cache.batch_select_indices(torch.tensor([4, 0, 5]))
    cache.reset(torch.tensor([2]))
    reset = cache.frontend_states[1]
    for x, y in zip(reset, prefix.frontend_states[1], strict=True):
        assert torch.equal(x[:2], y)
    assert (reset.sal_pos[2] == -1).all() and (reset.sal_score[2] == -1).all()
    assert not reset.win_sal[2].count_nonzero()
    assert not reset.pos_z[2].count_nonzero()


@pytest.mark.parametrize(("device", "eviction"), [("cpu", False), ("cuda", False), ("cuda", True)])
@torch.no_grad()
def test_hybrid_generation_matches_uncached_forward(tokenizer, device, eviction):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(63)
    model = _hybrid_student(tiny_qwen("27b"), eviction=eviction)
    mixer = model.model.layers[1].tmix
    assert isinstance(mixer, HybridFrontendRwkvAttention) and mixer.far_agqa_rank == 8
    mixer.far_k_up.weight.normal_(std=0.1)
    mixer.far_v_up.weight.normal_(std=0.1)
    if device == "cuda":
        modeling.apply_mixed_precision(model)
    engine = Qwen35RWKVInferenceEngine(model, tokenizer, device=device)
    # Different prefix lengths exercise padded prefill and wrap the ring at different steps.
    prompts = [[3, 5, 4], list(range(6, 16))]
    options = {"temperature": 0, "max_tokens": 12, "ignore_eos": True}
    result = engine._generate(prompts, options)
    graph = engine._decode_graph
    assert (graph is not None) == (device == "cuda")
    if graph is not None:
        assert graph.cache.get_seq_length() == 21
        assert graph.cache.frontend_states[1].row_pos.tolist() == [14, 21]
        for batch in (prompts[::-1], prompts[:1]):
            eager = engine._generate(batch, options | {"stop": "unreachable"})
            assert engine._generate(batch, options) == eager
            assert (engine._decode_graph is graph) == (len(batch) == len(prompts))
            assert engine._decode_graph.cache.get_seq_length() == max(map(len, batch)) + 11
    for prompt, tokens, scores in zip(
        prompts, result["response_ids"], result["response_logprobs"], strict=True,
    ):
        ids = torch.tensor([prompt + tokens[:-1]], device=device)
        logits = model(ids, use_cache=False).logits[0, len(prompt) - 1 :].float()
        assert tokens == logits.argmax(-1).tolist()
        torch.testing.assert_close(
            torch.tensor(scores), logits.log_softmax(-1).amax(-1).cpu(),
            rtol=0, atol=0.02 if device == "cuda" else 1e-4,
        )


@pytest.mark.parametrize("stop", [None, "unreachable"])
def test_repetition_penalty_preserves_policy_logprobs(student, tokenizer, stop):
    engine = Qwen35RWKVInferenceEngine(student, tokenizer)
    logits = torch.full((2, 1, 32), -10.0)
    logits[:, 0, [0, 5, 6, 7]] = torch.tensor([[3.5, 8, 6, 5], [-3.5, -2, -3, -5]])
    student.forward = Mock(return_value=SimpleNamespace(logits=logits, cache=None))
    result = engine._generate(
        [[5, 5, 7], [5]],
        {"max_tokens": 2, "temperature": 0, "repetition_penalty": 2.0, "stop": stop},
    )
    # Penalize each token once, including generated 6 but excluding left padding (0).
    assert result["response_ids"] == [[6, 5], [6, 0]]
    expected = logits[:, 0].log_softmax(-1).gather(1, torch.tensor(result["response_ids"]))
    torch.testing.assert_close(torch.tensor(result["response_logprobs"]), expected)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_token_stop_matches_string_stop_path(student, tokenizer, monkeypatch, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    engine = Qwen35RWKVInferenceEngine(student, tokenizer, device=device)
    prompts = [[3, 5, 4], [7], [8, 9]]
    tokens = torch.tensor([[5, 6, 7], [8, 6, 7], [2, 6, 9], [8, 6, 8], [8, 2, 8]], device=device)
    options = {"max_tokens": 5, "min_tokens": 3, "stop_token_ids": [2, 9], "temperature": 0.7}

    def generate(options):
        steps = iter(enumerate(tokens, 1))

        def sample(logits, **kwargs):
            step, ids = next(steps, (6, tokens[-1]))
            assert torch.isneginf(logits[:, [2, 9]]).all().item() == (step < options["min_tokens"])
            return ids[:, None]

        monkeypatch.setattr(opd, "_sample", Mock(side_effect=sample))
        return engine._generate(prompts, options)

    fast = generate(options)
    assert fast == generate(options | {"stop": ["unreachable"]})
    assert fast["response_ids"] == [[5, 8, 2], [6, 6, 6, 6, 2], [7, 7, 9]]
    assert fast["stop_reasons"] == ["stop", "stop", "stop"]
    assert generate(options | {"max_tokens": 128}) == fast
    assert opd._sample.call_count == (64 if device == "cuda" else 5)

    limited = generate(options | {"max_tokens": 4})
    assert limited == generate(options | {"max_tokens": 4, "stop": "unreachable"})
    assert limited["stop_reasons"] == ["stop", "length", "stop"]
    assert [len(scores) for scores in limited["response_logprobs"]] == [3, 4, 3]
    assert generate(options | {"stop": "question t8"}) == fast
    by_string = generate(options | {"stop": "question t8", "min_tokens": 2})
    assert by_string["response_ids"][0] == [5, 8]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_decode_graph_across_weight_updates(student, tokenizer, tmp_path):
    original, updated = tmp_path / "original", tmp_path / "updated"
    student.save_pretrained(original)
    with torch.no_grad():
        student.lm_head.weight.zero_()
    student.save_pretrained(updated)
    engine = Qwen35RWKVInferenceEngine(original, tokenizer, device="cuda", dtype=torch.bfloat16)
    prompts = [[3, 5, 4], [7], [8, 9]]
    options = {"temperature": 0, "max_tokens": 4, "ignore_eos": True}

    def check(prompts):
        eager = engine._generate(prompts, options | {"stop": "unreachable"})
        assert engine._generate(prompts, options) == eager
        return eager

    async def exercise():
        before = check(prompts)
        graph = ref(engine._decode_graph)
        for checkpoint in (updated, original):
            await engine.sleep()
            assert engine._decode_graph is None
            assert graph() is None
            await engine.update_named_weights({"checkpoint_path": checkpoint})
            await engine.wake_up()
            after = check(prompts)
            graph = ref(engine._decode_graph)
            if checkpoint == updated:
                assert after["response_logprobs"][0] == pytest.approx([-math.log(32)] * 4)
                assert after != before
            else:
                assert after == before

        await engine.update_named_weights({"checkpoint_path": updated})
        assert check(prompts)["response_logprobs"][0] == pytest.approx([-math.log(32)] * 4)
        assert engine._decode_graph is graph()
        check(prompts[:1])
        assert graph() is None
        assert engine._decode_graph.inputs.shape == (1, 1)

    asyncio.run(exercise())


@pytest.mark.parametrize(("batched", "enable_thinking"), [(False, True), (True, False)])
def test_skyrl_gym_gsm8k_rollout(student, tmp_path, monkeypatch, batched, enable_thinking):
    # Text prompt formatting from https://huggingface.co/Qwen/Qwen3.5-2B/blob/main/chat_template.jinja
    template = (
        r"{% for m in messages %}{{ '<|im_start|>' ~ m.role ~ '\n' ~ (m.content | trim) "
        r"~ '<|im_end|>\n' }}{% endfor %}"
        r"{% if add_generation_prompt %}{{ '<|im_start|>assistant\n<think>\n' }}"
        r"{% if enable_thinking is false %}{{ '\n</think>\n\n' }}{% endif %}{% endif %}"
    )
    words = [
        "<pad>", "<unk>", "<|im_end|>", "<|im_start|>", "system", "user", "assistant",
        "question", "<think>", "</think>",
    ]
    tokenizer = _make_tokenizer(
        words,
        template,
        eos_token="<|im_end|>",
        bos_token="<|im_start|>",
        extra_special_tokens=["<think>", "</think>"],
    )
    checkpoint = tmp_path / "student"
    student.save_pretrained(checkpoint)
    tokenizer.save_pretrained(checkpoint)
    messages = [{"role": "user", "content": "question"}]
    row = {"prompt": messages, "reward_spec": {"method": "rule", "ground_truth": "42"}}
    train_path, eval_path = tmp_path / "train.parquet", tmp_path / "eval.parquet"
    pq.write_table(pa.Table.from_pylist([row]), train_path)
    pq.write_table(pa.Table.from_pylist([row | {"env_class": "aime"}]), eval_path)
    cfg = build_opd_config(
        checkpoint,
        checkpoint,
        [train_path],
        val_data=[eval_path],
        overrides={
            "trainer.bf16": False,
            "trainer.placement.colocate_all": False,
            "generator.batched": batched,
            "generator.chat_template_kwargs": {"enable_thinking": enable_thinking},
            "generator.max_input_length": 32,
            "generator.sampling_params.max_generate_length": 3,
            "generator.sampling_params.temperature": 0.0,
            "generator.sampling_params.additional_kwargs": {"ignore_eos": True},
            "environment.skyrl_gym.max_env_workers": 0,
        },
    )
    monkeypatch.setattr(gym, "registry", gym.registry.copy())
    builtin = gym.spec("aime")
    exp = Qwen35OnPolicyDistillationExp(cfg, rollout_device="cpu")
    assert exp._server_groups is exp._prefill_server_groups is exp._decode_server_groups is None
    assert exp._inference_router is None
    engine = exp.get_inference_client()
    assert engine.model.dtype == torch.float32
    generator = exp.get_generator(cfg, exp.tokenizer, engine)
    assert isinstance(generator, SkyRLGymGenerator)
    assert generator.batched is batched
    assert cfg.generator.chat_template_kwargs == {"enable_thinking": enable_thinking}
    assert gym.spec("aime") is builtin
    gsm8k_class = erwkv.load_env_creator(erwkv.spec("gsm8k").entry_point)
    assert issubclass(gym.spec("gsm8k").entry_point, gsm8k_class)
    dataset = exp.train_dataset
    generator_input, _ = prepare_generator_input(
        dataset.collate_fn([dataset[0]]),
        n_samples_per_prompt=1,
        sampling_params=None,
        default_env_class=cfg.environment.env_class,
        training_phase=TRAINING_PHASE_TRAIN,
        global_step=0,
    )

    async def exercise():
        result = await generator.generate(generator_input, disable_tqdm=True)
        rendered = "<|im_start|>user\nquestion<|im_end|>\n<|im_start|>assistant\n<think>\n"
        if not enable_thinking:
            rendered += "\n</think>\n\n"
        prompt = tokenizer.encode(rendered, add_special_tokens=False)
        assert result["prompt_token_ids"] == [prompt]
        assert await engine.render_chat_completion({"json": {"messages": messages}}) == {
            "token_ids": prompt
        }
        if not batched:
            assert result["env_metrics"][0]["turns"] == 1
        assert result["stop_reasons"] == ["length"]
        (response,) = result["response_ids"]
        assert len(response) == 3
        assert result["loss_masks"] == [[1, 1, 1]]
        direct = await engine.generate({"prompts": [messages]})
        assert result["response_ids"] == direct["response_ids"]
        assert result["rollout_logprobs"] == direct["response_logprobs"]
        torch.testing.assert_close(
            torch.tensor(result["rollout_logprobs"][0]),
            _expected_logprobs(student, prompt, response),
            atol=1e-4,
            rtol=0,
        )

    asyncio.run(exercise())
    cfg.environment.env_class = "unknown-env"
    with pytest.raises(ValueError, match="unknown-env"):
        exp.get_generator(cfg, exp.tokenizer, engine)


def test_sampler_sync_creates_checkpoint_root(student, tokenizer, tmp_path, monkeypatch):
    ckpt_path = tmp_path / "training" / "checkpoints"
    cfg = build_opd_config(
        "student",
        "teacher",
        [],
        overrides={"trainer.ckpt_path": str(ckpt_path), "trainer.placement.colocate_all": False},
    )
    engine = Qwen35RWKVInferenceEngine(deepcopy(student), tokenizer)
    with torch.no_grad():
        student.model.layers[1].tmix.r_proj.weight.add_(0.1)

    def export_weights(dispatch_method, worker_method, export_dir, tokenizer):
        assert (dispatch_method, worker_method) == ("pass_through", "save_hf_model")
        assert tokenizer is None
        assert ckpt_path.is_dir()
        student.save_pretrained(export_dir)
        return []

    actor_group = Mock(async_run_ray_method=Mock(side_effect=export_weights))
    monkeypatch.setattr(deadline, "ray_get", lambda refs, operation: refs)
    dispatch = _OPDWorkerDispatch(cfg, actor_group, inference_engine_client=engine)
    assert not ckpt_path.exists()
    asyncio.run(dispatch.save_weights_for_sampler())
    actor_group.async_run_ray_method.assert_called_once()
    assert ckpt_path.is_dir()
    assert list(ckpt_path.iterdir()) == []
    assert dispatch.last_weight_sync_seconds is not None
    torch.testing.assert_close(engine.model.state_dict(), student.state_dict(), rtol=0, atol=0)


def test_opd_reward_and_advantage():
    trainer = Qwen35OnPolicyDistillationTrainer.__new__(Qwen35OnPolicyDistillationTrainer)
    trainer.all_metrics = {}
    trainer.cfg = build_opd_config(
        "student", "teacher", [], overrides={"generator.sampling_params.max_generate_length": 2}
    )
    batch = TrainingInputBatch(
        {
            "action_log_probs": torch.tensor([[-1.0, -3.0], [-2.0, -10.0]]),
            "base_action_log_probs": torch.tensor([[-2.0, -1.0], [-4.0, -20.0]]),
            "loss_mask": torch.tensor([[1, 1], [1, 0]]),
        }
    )
    result = trainer.apply_reward_kl_penalty(batch)
    expected = torch.tensor([[-1.0, 2.0], [-2.0, 0.0]])
    assert result is batch
    torch.testing.assert_close(batch["rewards"], expected)
    assert trainer.all_metrics == pytest.approx(
        {
            "opd/reverse_kl_mean": 1 / 3,
            "opd/reward_mean": -1 / 3,
            "opd/response_len_p50": 1.5,
            "opd/response_len_p90": 1.9,
            "opd/response_len_max": 2.0,
            "opd/length_hit_rate": 0.5,
            "opd/natural_stop_rate": 0.5,
        }
    )
    assert AdvantageEstimatorRegistry.get("no_op") is compute_no_op_advantage
    advantages, returns = compute_no_op_advantage(token_level_rewards=batch["rewards"])
    torch.testing.assert_close(advantages, expected)
    torch.testing.assert_close(returns, expected)


def test_hf_model_wrapper_and_checkpointing(student, tmp_path):
    student.save_pretrained(tmp_path)
    config = AutoConfig.from_pretrained(tmp_path, trust_remote_code=True)
    assert isinstance(config, Qwen35RWKVConfig)
    loaded = AutoModelForCausalLM.from_pretrained(tmp_path, trust_remote_code=True)
    assert isinstance(loaded, Qwen35RWKVForCausalLM)
    bf16 = AutoModelForCausalLM.from_pretrained(tmp_path, dtype=torch.bfloat16)
    assert bf16.model.layers[1].tmix.r_scale.item() == pytest.approx(1.0001)
    assert bf16.model.layers[1].tmix.r_scale.dtype == torch.float32

    wrapper = HFModelWrapper(
        str(tmp_path),
        bf16=False,
        use_flash_attention_2=False,
        remove_microbatch_padding=False,
    )
    sequences = torch.tensor([[3, 4, 5, 6], [0, 7, 8, 9]])
    mask = sequences.ne(0)
    wrapper.eval()
    scores = wrapper(sequences, num_actions=2, attention_mask=mask)
    expected = torch.stack(
        [
            _expected_logprobs(student, [3, 4], [5, 6]),
            _expected_logprobs(student, [7], [8, 9]),
        ]
    )
    torch.testing.assert_close(scores, expected, atol=1e-4, rtol=0)

    wrapper.train()
    wrapper.gradient_checkpointing_enable()
    assert all(layer.gradient_checkpointing for layer in wrapper.model.model.layers)
    checkpointed = wrapper(sequences, num_actions=2, attention_mask=mask)
    torch.testing.assert_close(checkpointed, scores)
    checkpointed.sum().backward()
    for index, projection in [(0, "in_proj_qkv"), (1, "r_proj")]:
        grad = getattr(wrapper.model.model.layers[index].tmix, projection).weight.grad
        assert grad is not None and grad.isfinite().all() and grad.abs().max() > 0


def test_rwkv_policy_train_scope(student, tmp_path):
    modeling.apply_mixed_precision(student)
    student.save_pretrained(tmp_path, max_shard_size="500KB")
    wrapper = HFModelWrapper(
        str(tmp_path), bf16=False, model_config_kwargs={"mixed_precision_dtype": None}
    )
    policy = wrapper.model
    worker = _OPDRwkvPolicyWorker.__new__(_OPDRwkvPolicyWorker)
    worker.sequence_parallel_size = 1
    worker._seq_parallel_monkey_patch(policy)

    assert policy.model.embed_tokens.weight is policy.lm_head.weight
    assert {name for name, param in policy.named_parameters() if param.requires_grad} == {
        name
        for name, _ in policy.named_parameters()
        if name == "model.norm.weight"
        or "_layernorm." in name
        or name.startswith("model.layers.1.tmix.")
    }
    before = student.state_dict()
    for name, param in policy.named_parameters(remove_duplicate=False):
        if not param.requires_grad:
            torch.testing.assert_close(param, before[name], rtol=0, atol=0)


def test_positive_bank_opd_projection_freeze():
    config = Qwen35RWKVConfig(
        tiny_qwen("2b").config, keep_gdn=True, gqa_local_window=1024, gqa_sink_tokens=4,
        gqa_far_positive_bank=True, gqa_far_eviction_only=True,
    )
    student = modeling.apply_mixed_precision(Qwen35RWKVForCausalLM(config))
    opd._set_rwkv_trainable(student, freeze_norms=True, projection_lr_scale=0.0)
    mixer = student.model.layers[1].tmix
    positive = {n: p for n, p in mixer.named_parameters() if n.startswith("far_pos_")}
    assert {"far_pos_mu_k", "far_pos_p", "far_pos_res_logit"} <= positive.keys()
    assert positive.keys().isdisjoint(opd._HYBRID_NATIVE_PARAMS | opd._RWKV_DECAY_PARAMS)
    assert all(p.requires_grad and p.dtype == torch.float32 for p in positive.values())
    assert not mixer.k_proj.weight.requires_grad and not mixer.o_proj.weight.requires_grad


def test_gkd_analytical_gradient_matches_autograd():
    rng = torch.Generator().manual_seed(42)
    t_hidden = torch.randn(7, 5, generator=rng)
    s_hidden = torch.randn(7, 5, generator=rng).requires_grad_()
    t_weight = torch.randn(11, 5, generator=rng)
    s_weight = torch.randn(11, 5, generator=rng).requires_grad_()
    t_logp = F.linear(t_hidden, t_weight).log_softmax(-1)
    s_logp = F.linear(s_hidden, s_weight).log_softmax(-1)
    expected = F.kl_div(s_logp, t_logp, reduction="none", log_target=True).sum(-1)
    expected_hidden, expected_head = torch.autograd.grad(expected.sum(), (s_hidden, s_weight))

    kl, entropy, hidden_grad, head_grad = opd._gkd_token_kl(
        t_hidden, s_hidden, t_weight, s_weight, 3, backward=True,
    )
    torch.testing.assert_close(kl, expected)
    torch.testing.assert_close(hidden_grad, expected_hidden)
    torch.testing.assert_close(head_grad, expected_head)
    expected_entropy = torch.stack([-(p.exp() * p).sum() for p in (s_logp, t_logp)])
    torch.testing.assert_close(entropy.float(), expected_entropy)


def test_gkd_validation_8192_quarters():
    def model(input_ids, use_cache):
        return SimpleNamespace(last_hidden_state=input_ids.float().unsqueeze(-1))

    teacher = SimpleNamespace(model=model, lm_head=SimpleNamespace(weight=torch.zeros(2, 1)))
    weight = torch.tensor([[0.0], [1.0]])
    student = SimpleNamespace(model=model, lm_head=SimpleNamespace(weight=weight))
    ids = torch.arange(8).reshape(2, 4).repeat_interleave(2048, dim=1)
    metrics = opd._gkd_validate(teacher, student, ids, 4096, 1, "cpu")
    # KL from a uniform teacher to softmax([0, x]) is log(cosh(x / 2)).
    expected = (ids.double() / 2).cosh().log()
    for length in (2048, 4096, 8192):
        prefix = f"gkd/val_kl_{length}"
        segment = expected[:, :length]
        assert metrics[prefix] == pytest.approx(segment.mean().item(), abs=1e-6)
        for i, quarter in enumerate(segment.chunk(4, dim=1), start=1):
            assert metrics[f"{prefix}_q{i}"] == pytest.approx(quarter.mean().item(), abs=1e-6)


def test_gkd_validation_interval(student, tokenizer, tmp_path, monkeypatch, capsys):
    student_path, teacher_path = tmp_path / "student", tmp_path / "teacher"
    student.save_pretrained(student_path)
    tokenizer.save_pretrained(student_path)
    tiny_qwen("2b").save_pretrained(teacher_path)
    train_data, val_bin = tmp_path / "train.parquet", tmp_path / "validation.bin"
    pq.write_table(pa.table({"prompt": [[{"role": "user", "content": "question"}]]}), train_data)
    documents = torch.arange(3 * 8192, dtype=torch.int32).reshape(3, 8192)
    documents.numpy().tofile(val_bin)
    val_bin.with_suffix(".json").write_text(json.dumps({"rows": 3, "context": 8192}))
    validate = Mock(side_effect=[
        {"gkd/val_kl_4096": short, "gkd/val_kl_8192": long}
        for short, long in [(0.1, 1.0), (0.2, 0.8), (0.15, 0.9), (0.05, 1.1)]
    ])
    save = Mock(return_value=({}, True))
    monkeypatch.setattr(opd, "_gkd_validate", validate)
    monkeypatch.setattr(opd, "_gkd_save", save)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sys, "argv", [
        "opd", "gkd", "--student", str(student_path), "--teacher", str(teacher_path),
        "--train-data", str(train_data), "--val-bin", str(val_bin), "--output", str(tmp_path),
        "--steps", "5", "--val-interval", "2", "--save-interval", "5", "--batch-per-gpu", "1",
        "--max-generate-length", "2", "--temperature", "0",
    ])
    opd.main()
    history = [
        json.loads(line.removeprefix("GKD_STEP ")) for line in capsys.readouterr().out.splitlines()
        if line.startswith("GKD_STEP ")
    ]
    assert [row["step"] for row in history] == [1, 2, 3, 4, 5]
    assert [row["step"] for row in history if "gkd/val_kl_4096" in row] == [2, 4, 5]
    assert validate.call_count == 4  # Baseline, interval steps and the final step.
    for call in validate.call_args_list:
        assert torch.equal(call.args[2].int(), documents)
    assert [call.args[4] for call in save.call_args_list] == [
        [tmp_path / "best"], [tmp_path / "step_5"],
    ]
    assert "gkd/checkpoint_accepted" in history[1]


@pytest.mark.parametrize("val_kl, bank_recall", [(None, 1.0), (0.8, 1.0), (1.2, 1.0), (0.8, 0.8)])
def test_run_on_policy_gkd_rwkv_scope(
    student, tokenizer, tmp_path, monkeypatch, capsys, val_kl, bank_recall,
):
    student_path = tmp_path / "student"
    teacher_path = tmp_path / "teacher"
    train_data = tmp_path / "train.parquet"
    output = tmp_path / "gkd"
    modeling.apply_mixed_precision(student)
    student.save_pretrained(student_path)
    tokenizer.save_pretrained(student_path)
    tiny_qwen("2b").save_pretrained(teacher_path)
    pq.write_table(pa.table({"prompt": [[{"role": "user", "content": "question"}]]}), train_data)
    recall = Mock(return_value={"bank_0_recall_1024_hit_at_1": bank_recall})
    monkeypatch.setattr(opd, "_gqa_recall", recall)

    if val_kl is None:
        opd.run_on_policy_gkd(
            student_path, teacher_path, train_data, output, steps=1, batch_per_gpu=1,
            max_input_length=2, max_generate_length=4, temperature=0, lr=1e-3, logit_chunk_size=3,
            device="cpu",
        )
    else:
        anchor = torch.tensor([[8, 9, 10, 11], [12, 13, 14, 15]], dtype=torch.int32)
        anchor_bin = tmp_path / "anchor.bin"
        anchor.numpy().tofile(anchor_bin)
        val_bin = tmp_path / "validation.bin"
        torch.zeros((16, 4096), dtype=torch.int32).numpy().tofile(val_bin)
        validate = Mock(side_effect=[{"gkd/val_kl_4096": value} for value in (1.0, val_kl)])
        monkeypatch.setattr(opd, "_gkd_validate", validate)
        generate = Mock(return_value={"response_ids": [[6, 7]]})
        monkeypatch.setattr(Qwen35RWKVInferenceEngine, "_generate", generate)

        teacher = opd.load_source(teacher_path, dtype=torch.float32).eval()
        reference = Qwen35RWKVForCausalLM.from_pretrained(student_path, dtype=None).float().train()
        opd._set_rwkv_trainable(reference)

        def exact_kl(ids, start):
            with torch.no_grad():
                target = teacher(ids, use_cache=False).logits[:, start:].log_softmax(-1)
            predicted = reference(ids, use_cache=False).logits[:, start:].log_softmax(-1)
            return F.kl_div(predicted, target, reduction="none", log_target=True).sum(-1).mean()

        on_policy_kl = exact_kl(torch.tensor([[5, 4, 6]]), 1)
        anchor_kl = exact_kl(anchor[:, :-1].long(), 0)
        expected = torch.autograd.grad(
            0.65 * on_policy_kl + 0.35 * anchor_kl,
            [param for param in reference.parameters() if param.requires_grad], allow_unused=True,
        )
        clip_grad = torch.nn.utils.clip_grad_norm_

        def check_gradient(masters, *args, **kwargs):
            for master, grad in zip(masters, expected, strict=True):
                torch.testing.assert_close(master.grad, grad, atol=1e-6, rtol=1e-4)
            return clip_grad(masters, *args, **kwargs)

        clip = Mock(side_effect=check_gradient)
        monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clip)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(sys, "argv", [
            "opd", "gkd", "--student", str(student_path), "--teacher", str(teacher_path),
            "--train-data", str(train_data), "--val-bin", str(val_bin), "--output", str(output),
            "--steps", "1", "--batch-per-gpu", "1", "--max-input-length", "2", "--lr", "1e-3",
            "--logit-chunk-size", "2", "--anchor-bin", str(anchor_bin),
            "--anchor-seqs-per-gpu", "2", "--anchor-seq-len", "4", "--anchor-weight", "0.35",
            "--temperature", "0.6", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.01",
            "--repetition-penalty", "1.05", "--no-freeze-norms",
        ])
        opd.main()
        generate.assert_called_once_with([[5, 4]], {
            "max_tokens": 16384, "temperature": 0.6, "top_p": 0.95, "top_k": 20,
            "min_p": 0.01, "repetition_penalty": 1.05,
        })
        clip.assert_called_once()

    [record] = [
        line for line in capsys.readouterr().out.splitlines() if line.startswith("GKD_STEP ")
    ]
    step = json.loads(record.removeprefix("GKD_STEP "))
    recall.assert_called_once()
    assert step["gkd/checkpoint_accepted"] is (bank_recall >= 0.9)
    assert step["gkd/on_policy_kl"] > 0
    assert step["policy/grad_norm"] > 0
    assert 1 <= step["opd/response_len_max"] <= 4
    if val_kl is not None:
        assert step["gkd/on_policy_kl"] == pytest.approx(on_policy_kl.item(), abs=1e-6)
        assert step["gkd/anchor_kl"] == pytest.approx(anchor_kl.item(), abs=1e-6)
    assert (output / "best").is_dir() is (val_kl == 0.8 and bank_recall >= 0.9)
    assert (output / "step_1").is_dir() is (bank_recall >= 0.9)

    checkpoint = output / "final"
    reloaded = Qwen35RWKVForCausalLM.from_pretrained(checkpoint, dtype=None)
    assert reloaded.model.embed_tokens.weight is reloaded.lm_head.weight
    assert AutoConfig.from_pretrained(checkpoint).tie_word_embeddings
    before = load_file(student_path / "model.safetensors")
    after = load_file(checkpoint / "model.safetensors")
    assert before.keys() == after.keys()
    assert not any("lora_" in key for key in after)
    frozen = [
        name for name in before
        if name in {"model.embed_tokens.weight", "lm_head.weight"} or ".mlp." in name
        or name.startswith("model.layers.0.tmix.")
    ]
    for name in frozen:
        assert after[name].dtype == before[name].dtype
        assert torch.equal(after[name].view(torch.uint8), before[name].view(torch.uint8)), name
    assert any(
        not torch.equal(before[name], after[name])
        for name in before if name.startswith("model.layers.1.tmix.")
    )


@pytest.mark.parametrize(
    "variant, scope, proj_scale",
    [
        ("2b", "rwkv", 1.0),
        ("27b", "rwkv", 0.0),
        ("35b", "rwkv", 0.1),
        ("2b", "tmix", 0.0),
        ("2b", "all", 1.0),
    ],
)
def test_gkd_hybrid_frozen_weights(variant, scope, proj_scale, tokenizer, tmp_path, monkeypatch):
    torch.manual_seed(42)
    source = tiny_qwen(variant)
    initial = modeling.apply_mixed_precision(_hybrid_student(
        source, gqa_far_q_rank=8, gqa_far_write_gate=True, gqa_far_router_stats=True,
        gqa_far_readout_rank=8,
    ))
    student_path, teacher_path = tmp_path / "student", tmp_path / "teacher"
    initial.save_pretrained(student_path)
    tokenizer.save_pretrained(student_path)
    source.save_pretrained(teacher_path)
    train_data = tmp_path / "train.parquet"
    # Supervise the router from the first response token, past W + sink.
    length = initial.config.gqa_local_window + initial.config.gqa_sink_tokens
    prompt = [{"role": "user", "content": "question " * length}]
    pq.write_table(pa.table({"prompt": [prompt]}), train_data)
    load = Mock(wraps=opd.load_source)
    save = Mock(wraps=opd._gkd_save)
    monkeypatch.setattr(opd, "load_source", load)
    monkeypatch.setattr(opd, "_gkd_save", save)
    monkeypatch.setattr(opd, "_gqa_recall", Mock(return_value={"recall_1024_hit_at_1": 1.0}))
    output = tmp_path / "gkd"
    opd.run_on_policy_gkd(
        student_path, teacher_path, train_data, output, steps=1, batch_per_gpu=1,
        max_generate_length=3, temperature=0, lr=1e-3, projection_lr_scale=proj_scale,
        train_scope=scope, freeze_norms=scope != "all", device="cpu",
    )
    load.assert_called_once_with(
        teacher_path, device=torch.device("cpu"), dtype=torch.float32, preserve_gdn_precision=True,
    )
    teacher, student = save.call_args.args[:2]
    torch.testing.assert_close(teacher.state_dict(), source.float().state_dict(), rtol=0, atol=0)
    assert all(not p.requires_grad and p.grad is None for p in teacher.parameters())
    assert (student.lm_head.weight is student.model.embed_tokens.weight) == (variant == "2b")
    before = load_file(student_path / "model.safetensors")
    after = load_file(output / "final" / "model.safetensors")
    assert before.keys() == after.keys()
    for name in (
        "far_router.weight", "far_q_up", "far_write_gate.weight", "far_write_gate.bias",
        "far_router_stats", "far_readout_b",
    ):
        key = f"model.layers.1.tmix.{name}"
        assert not torch.equal(before[key], after[key]), name
    if scope == "all":
        pointers = {p.data_ptr() for p in teacher.parameters()}
        assert all(p.data_ptr() not in pointers for p in student.parameters())
        return

    assert student.model.embed_tokens is teacher.model.embed_tokens
    assert student.lm_head is teacher.lm_head
    if scope == "rwkv":
        assert student.model.layers[0].tmix is teacher.model.layers[0].linear_attn
    else:
        assert student.model.layers[0].tmix is not teacher.model.layers[0].linear_attn
        assert not torch.equal(
            before["model.layers.0.tmix.in_proj_qkv.weight"],
            after["model.layers.0.tmix.in_proj_qkv.weight"],
        )
    for layer, original in zip(student.model.layers, teacher.model.layers, strict=True):
        assert layer.mlp is original.mlp
    frozen_tmix = (
        opd._HYBRID_NATIVE_PARAMS if proj_scale == 0.0
        else ({"g2"} if proj_scale < 1.0 else set())
    )
    for name, param in student.named_parameters():
        is_rwkv = name.startswith("model.layers.1.tmix.")
        is_gdn = name.startswith("model.layers.0.tmix.")
        suffix = name.removeprefix("model.layers.1.tmix.")
        expected = (is_rwkv and suffix not in frozen_tmix) or (scope == "tmix" and is_gdn)
        assert param.requires_grad == expected, name
        if not param.requires_grad:
            assert before[name].dtype == after[name].dtype
            assert torch.equal(before[name].view(torch.uint8), after[name].view(torch.uint8)), name


@pytest.mark.parametrize("checkpointing", [False, True])
@pytest.mark.parametrize("with_v_first", [False, True])
def test_contiguous_padded_rwkv_spans(checkpointing, with_v_first, student, monkeypatch):
    config = Qwen35RWKVConfig(
        student.config.source_config, keep_gdn=True, gqa_tmix_hidden_size=128, gqa_head_size=64
    )
    model = Qwen35RWKVForCausalLM(config).train()
    layer = model.model.layers[1]
    with torch.no_grad():
        layer.tmix.x_r.fill_(0.25)
        layer.tmix.x_v.fill_(0.5)
        layer.tmix.w0.fill_(-2)
        layer.tmix.a0.fill_(-1)
        layer.tmix.v0.zero_()
    reference = deepcopy(layer)
    if checkpointing:
        model.activation_checkpointing_enable()
    assert layer.gradient_checkpointing is checkpointing

    mask = torch.tensor(
        [[0, 0, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0], [0, 1, 1, 1, 1, 0], [0, 0, 0, 0, 0, 0]],
        dtype=torch.bool,
    )
    hidden = torch.randn(*mask.shape, config.hidden_size, requires_grad=True)
    ref_hidden = hidden.detach().clone().requires_grad_()
    v_first = ref_v_first = None
    if with_v_first:
        v_first = torch.randn(*mask.shape, layer.tmix.tmix_hidden_size, requires_grad=True)
        ref_v_first = v_first.detach().clone().requires_grad_()

    forward = Mock(wraps=modeling.rwkv_forward)
    monkeypatch.setattr(modeling, "rwkv_forward", forward)
    cache = Qwen35RWKVCache(config).for_layer(1)
    expected, expected_first = reference(ref_hidden, ref_v_first, cache=cache, mask=mask)
    forward.assert_not_called()
    expected_first = expected_first.masked_fill(~mask[..., None], 0)
    actual, actual_first = layer(hidden, v_first, mask=mask)
    assert [call.args[1].shape[1] for call in forward.call_args_list] == [4, 3, 4]
    assert all(call.kwargs == {"cache": None} for call in forward.call_args_list)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_first, expected_first)
    assert torch.count_nonzero(actual_first[~mask]) == 0

    output_grad = torch.randn_like(actual)
    first_grad = torch.randn_like(actual_first)
    torch.autograd.backward((actual, actual_first), (output_grad, first_grad))
    torch.autograd.backward((expected, expected_first), (output_grad, first_grad))
    torch.testing.assert_close(hidden.grad, ref_hidden.grad)
    if with_v_first:
        torch.testing.assert_close(v_first.grad, ref_v_first.grad)
    for (name, param), ref_param in zip(
        layer.named_parameters(), reference.parameters(), strict=True
    ):
        # Batched and per-row FP32 reductions sum parameter gradients in different orders.
        torch.testing.assert_close(
            param.grad, ref_param.grad, atol=5e-5, rtol=1e-6, msg=lambda msg: f"{name}: {msg}",
        )


def test_downstream_gate():
    source = dict.fromkeys(STANDARD_BENCHMARKS, 0.7)

    def compare(before, after):
        def report(scores):
            return {
                "evaluation": {"samples_per_suite": 1},
                "benchmarks": {
                    name: {"score": score, "count": 1, "documents": [name]}
                    for name, score in scores.items()
                },
            }

        return compare_eval_reports(report(before), report(after))

    assert check_downstream_gate(compare(source, source | {"MMLU": 0.651, "MBPP": 0.99}))
    assert not check_downstream_gate(compare(source, source | {"MMLU": 0.65}))
    assert not check_downstream_gate(compare(source, source | {"MMLU": 0.64}))
    partial = {name: score for name, score in source.items() if name != "MBPP"}
    assert not check_downstream_gate(compare(partial, partial))


def test_prepare_parquet_and_build_config(tmp_path, monkeypatch):
    paths = []
    code_truth = {"test_list": ["assert solution(1) == 2"], "test_setup_code": ""}
    for name, truth, extra in [
        ("gsm8k", "42", {"split": "train"}),
        (
            "mmlu",
            "A",
            {
                "split": "train",
                "choices": ["42", "43"],
            },
        ),
        ("mbpp", code_truth, {"split": "train"}),
    ]:
        path = tmp_path / f"{name}.parquet"
        pq.write_table(
            pa.Table.from_pylist(
                [
                    {
                        "prompt": [{"role": "user", "content": "Question"}],
                        "env_class": name,
                        "reward_spec": {"method": "rule", "ground_truth": truth},
                        "extra_info": extra,
                    }
                ]
            ),
            path,
        )
        paths.append(path)
    combined = prepare_opd_parquet(paths, tmp_path / "combined.parquet")
    rows = pq.read_table(combined).to_pylist()
    assert [row["env_class"] for row in rows] == ["gsm8k", "mmlu", "mbpp"]
    assert rows[1]["extra_info"]["choices"] == ["42", "43"]
    assert rows[0]["reward_spec"]["ground_truth"] == "42"
    monkeypatch.setattr(gym, "registry", gym.registry.copy())
    register_erwkv_envs(["mbpp"])
    with gym.make("mbpp", extras=rows[2]) as env:
        assert env.ground_truth == code_truth
    invalid = tmp_path / "invalid.parquet"
    pq.write_table(pa.table({"prompt": ["question"]}), invalid)
    with pytest.raises(ValueError, match="missing fields"):
        prepare_opd_parquet([invalid], combined)
    assert pq.read_table(combined).to_pylist() == rows

    cfg = build_opd_config("student", "teacher", [combined], val_data=paths, gpus=8)
    validate_cfg(cfg)
    assert cfg.data.train_data == [str(combined)]
    assert cfg.trainer.policy.model.path == "student"
    assert cfg.trainer.ref.model.path == "teacher"
    assert cfg.trainer.ref.language_model_only
    assert not cfg.trainer.remove_microbatch_padding
    assert cfg.trainer.algorithm.advantage_estimator == "no_op"
    assert cfg.trainer.algorithm.policy_loss_type == "importance_sampling"
    assert cfg.trainer.algorithm.use_kl_in_reward and not cfg.trainer.algorithm.use_kl_loss
    assert not cfg.generator.batched and cfg.generator.chat_template_kwargs == {}
    assert cfg.generator.inference_engine.num_engines == 8


def test_generate_tokens_stops_repetition_loops_early(tokenizer):
    eos = tokenizer.eos_token_id
    # Row 0 finishes naturally via EOS at step 40; Row 1 repeats a 32-token cycle forever.
    cycle = list(range(10, 42))
    calls = {"count": 0}

    class _DummyModel:
        def __call__(self, input_ids, cache=None, use_cache=True, logits_to_keep=1):
            step = calls["count"]
            calls["count"] += 1
            batch = input_ids.shape[0]
            logits = torch.full((batch, 1, 64), -10.0)
            row0_tok = eos if step == 39 else (5 + (step % 5))
            row1_tok = cycle[step % len(cycle)]
            logits[0, 0, row0_tok] = 10.0
            logits[1, 0, row1_tok] = 10.0
            return SimpleNamespace(logits=logits, cache=cache)

    engine = Qwen35RWKVInferenceEngine.__new__(Qwen35RWKVInferenceEngine)
    engine.model = _DummyModel()
    engine.tokenizer = tokenizer
    engine._decode_graph = None

    ids, logprobs, reasons = engine._generate_tokens(
        torch.tensor([[1], [1]]),
        cache=None,
        sample=lambda logits: logits.argmax(dim=-1, keepdim=True),
        stops={eos},
        min_tokens=0,
        max_tokens=512,
        repeat_block_size=32,
        repeat_max_count=2,
        repeat_check_interval=128,
    )
    assert calls["count"] == 128  # Broke out at the first check instead of decoding all 512 tokens.
    assert len(ids[0]) == 40 and ids[0][-1] == eos and reasons[0] == "stop"
    assert len(ids[1]) == 64 and ids[1] == cycle * 2 and reasons[1] == "length"
    assert [len(row) for row in logprobs] == [40, 64]

    # Verify trainer telemetry partitions natural EOS, loop early-stop, and length cap.
    trainer = Qwen35OnPolicyDistillationTrainer.__new__(Qwen35OnPolicyDistillationTrainer)
    trainer.all_metrics = {}
    trainer.tokenizer = tokenizer
    trainer.cfg = build_opd_config(
        "student", "teacher", [], overrides={"generator.sampling_params.max_generate_length": 128}
    )
    responses = [*ids, list(range(128))]
    loss_masks = [[1] * len(row) for row in responses]
    loss_masks[0][10:20] = [0] * 10
    seqs, _, response_mask, _, loss_mask, *_ = convert_prompts_responses_to_batch_tensors(
        tokenizer.pad_token_id, [[1]] * 3, responses, [[0.0] * len(row) for row in responses],
        loss_masks,
    )
    batch = TrainingInputBatch(
        {
            "sequences": seqs,
            "response_mask": response_mask,
            "action_log_probs": torch.full((3, 128), -0.5),
            "base_action_log_probs": torch.full((3, 128), -1.0),
            "loss_mask": loss_mask,
        }
    )
    trainer.apply_reward_kl_penalty(batch)
    torch.testing.assert_close(batch["loss_mask"], loss_mask)
    assert trainer.all_metrics["opd/response_len_p50"] == 64
    assert trainer.all_metrics["opd/natural_stop_rate"] == pytest.approx(1 / 3)
    assert trainer.all_metrics["opd/early_loop_stop_rate"] == pytest.approx(1 / 3)
    assert trainer.all_metrics["opd/length_hit_rate"] == pytest.approx(1 / 3)


@pytest.mark.parametrize("layer_weight", [0.0, 0.75])
def test_gkd_hidden_weight_matches_autograd(layer_weight):
    torch.manual_seed(7)
    source = tiny_qwen("2b").float().eval().requires_grad_(False)
    student = _hybrid_student(source).float().train()
    student.model.layers[0].tmix = deepcopy(student.model.layers[0].tmix)
    for param in student.parameters():
        param.requires_grad_(False)
    for param in student.model.layers[1].tmix.parameters():
        param.requires_grad_(True)
    # Exercise supervision on both an intermediate and the final pre-norm layer.
    if layer_weight:
        student.model.layers[0].input_layernorm.requires_grad_(True)
    params = [p for p in student.parameters() if p.requires_grad]
    masters = [p.detach().clone() for p in params]
    prompt = [1, 2, 3, 4]
    response = [5, 6, 7]
    hidden_weight = 0.5

    metrics, grad_norm = opd._gkd_train_batch(
        source, student, [prompt], [response], params, masters,
        chunk_size=2, world_size=1, device=torch.device("cpu"), hidden_weight=hidden_weight,
        layer_hidden_weight=layer_weight,
    )
    assert grad_norm is not None and metrics["gkd/on_policy_hidden_nmse"] > 0

    ids = torch.tensor([prompt + response[:-1]], dtype=torch.long)
    start = len(prompt) - 1
    with torch.no_grad():
        t_hidden, t_layers = opd._decoder_states(source.model, ids, capture=True)
        t_hidden = t_hidden[0, start:]
        t_logp = F.linear(t_hidden, source.lm_head.weight).log_softmax(-1)
    s_hidden, s_layers = opd._decoder_states(student.model, ids, capture=True)
    s_hidden = s_hidden[0, start:]
    s_logp = F.linear(s_hidden, student.lm_head.weight).log_softmax(-1)
    kl = (t_logp.exp() * (t_logp - s_logp)).sum(dim=-1)
    denom = t_hidden.pow(2).sum(dim=-1).clamp_min(1e-6)
    nmse = (s_hidden - t_hidden).pow(2).sum(dim=-1) / denom
    loss = (kl + hidden_weight * nmse).mean()
    if layer_weight:
        layer_loss = torch.stack([
            (s[:, start:] - t[:, start:]).square().sum() / t[:, start:].square().sum()
            for s, t in zip(s_layers, t_layers, strict=True)
        ]).mean()
        assert metrics["gkd/on_policy_layer_hidden_nmse"] == pytest.approx(layer_loss.item())
        loss = loss + layer_weight * layer_loss
    else:
        assert "gkd/on_policy_layer_hidden_nmse" not in metrics
    ref_grads = torch.autograd.grad(loss, params, allow_unused=True)
    # Match clip_grad_norm_(..., 1.0) applied inside _gkd_train_batch.
    ref_total = torch.linalg.vector_norm(
        torch.stack([torch.linalg.vector_norm(g) for g in ref_grads if g is not None])
    )
    clip = min(1.0, 1.0 / (ref_total.item() + 1e-6))
    assert metrics["gkd/on_policy_hidden_nmse"] == pytest.approx(nmse.mean().item(), rel=1e-5)
    for master, ref_grad in zip(masters, ref_grads, strict=True):
        if ref_grad is None:
            assert master.grad is None
        else:
            torch.testing.assert_close(master.grad, ref_grad * clip, rtol=1e-4, atol=1e-5)


def test_gkd_mini_batch_and_gdn_lr_scale(tokenizer, tmp_path, monkeypatch):
    torch.manual_seed(42)
    source = tiny_qwen("2b")
    initial = modeling.apply_mixed_precision(_hybrid_student(source))
    student_path, teacher_path = tmp_path / "student", tmp_path / "teacher"
    initial.save_pretrained(student_path)
    tokenizer.save_pretrained(student_path)
    source.save_pretrained(teacher_path)
    train_data = tmp_path / "train.parquet"
    prompt = [{"role": "user", "content": "question " * 4}]
    pq.write_table(pa.table({"prompt": [prompt] * 4}), train_data)

    captured_groups = []
    step_calls = []
    orig_adamw = torch.optim.AdamW

    class _SpyAdamW(orig_adamw):
        def __init__(self, param_groups, **kwargs):
            captured_groups.extend(param_groups)
            super().__init__(param_groups, **kwargs)

        def step(self, *a, **kw):
            step_calls.append(1)
            return super().step(*a, **kw)

    monkeypatch.setattr(torch.optim, "AdamW", _SpyAdamW)
    monkeypatch.setattr(opd, "_gqa_recall", Mock(return_value={"recall_1024_hit_at_1": 1.0}))
    with pytest.raises(ValueError, match="Invalid GKD"):
        opd.run_on_policy_gkd(
            student_path, teacher_path, train_data, tmp_path / "bad",
            steps=1, batch_per_gpu=4, mini_batch_per_gpu=3, device="cpu",
        )

    history = opd.run_on_policy_gkd(
        student_path, teacher_path, train_data, tmp_path / "out",
        steps=1, batch_per_gpu=4, mini_batch_per_gpu=2, max_generate_length=3,
        temperature=0, lr=1e-3, projection_lr_scale=0.0, decay_lr_scale=0.1, gdn_lr_scale=0.05,
        hidden_weight=0.25, layer_hidden_weight=0.125, reverse_kl_weight=0.5, trim_loops=True,
        train_scope="tmix", freeze_norms=True, device="cpu",
    )
    assert len(step_calls) == 2
    assert opd._RWKV_DECAY_PARAMS == {"w0", "w1", "w2", "a0", "a1", "a2", "k_k", "k_a"}
    decay = next(g for g in captured_groups if g["initial_lr"] == 1e-4)
    assert len(decay["params"]) == len(opd._RWKV_DECAY_PARAMS)
    assert sorted(g["initial_lr"] for g in captured_groups) == pytest.approx([5e-5, 1e-4, 1e-3])
    assert history[0]["gkd/on_policy_hidden_nmse"] > 0
    assert history[0]["gkd/on_policy_layer_hidden_nmse"] > 0
    assert history[0]["gkd/trimmed_rollout_rate"] == 0.0


@pytest.mark.parametrize("reverse_kl_weight", [0.5, 1.0])
def test_gkd_reverse_kl_matches_autograd(reverse_kl_weight):
    torch.manual_seed(11)
    t_hidden = torch.randn(5, 8)
    s_hidden = torch.randn(5, 8, requires_grad=True)
    t_weight = torch.randn(16, 8)
    s_weight = torch.randn(16, 8, requires_grad=True)

    kl, _, hidden_grad, head_grad = opd._gkd_token_kl(
        t_hidden, s_hidden.detach(), t_weight, s_weight, chunk_size=2,
        backward=True, reverse_kl_weight=reverse_kl_weight,
    )
    t_logp = F.linear(t_hidden, t_weight).log_softmax(-1)
    s_logp = F.linear(s_hidden, s_weight).log_softmax(-1)
    fwd = (t_logp.exp() * (t_logp - s_logp)).sum(dim=-1)
    rev = (s_logp.exp() * (s_logp - t_logp)).sum(dim=-1)
    mixed = (1.0 - reverse_kl_weight) * fwd + reverse_kl_weight * rev
    ref_h, ref_w = torch.autograd.grad(mixed.sum(), (s_hidden, s_weight))
    torch.testing.assert_close(kl, mixed.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(hidden_grad, ref_h, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(head_grad, ref_w, rtol=1e-5, atol=1e-5)


def test_trim_repetition_loop():
    clean = list(range(100))
    assert opd._trim_repetition_loop(clean) == clean
    prefix = list(range(50))
    loop = list(range(100, 140))
    assert opd._trim_repetition_loop(prefix + loop + loop + loop) == prefix + loop
    short_loop = [7, 8, 9, 10]
    assert opd._trim_repetition_loop(prefix + short_loop * 12) == prefix + short_loop
