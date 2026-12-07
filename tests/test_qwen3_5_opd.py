import asyncio
import json
import math
from copy import deepcopy
from unittest.mock import Mock

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast

pytest.importorskip("skyrl")
pytest.importorskip("erwkv")

from erwkv.envs import registration as erwkv  # noqa: E402
from skyrl.backends.skyrl_train.training_batch import TrainingInputBatch  # noqa: E402
from skyrl.backends.skyrl_train.utils.ppo_utils import AdvantageEstimatorRegistry  # noqa: E402
from skyrl.backends.skyrl_train.workers.model_wrapper import HFModelWrapper  # noqa: E402
from skyrl.train.generators.base import TRAINING_PHASE_TRAIN  # noqa: E402
from skyrl.train.generators.skyrl_gym_generator import SkyRLGymGenerator  # noqa: E402
from skyrl.train.generators.utils import prepare_generator_input  # noqa: E402
from skyrl.train.utils import deadline, validate_cfg  # noqa: E402
from skyrl_gym.envs import registration as gym  # noqa: E402
from skyrl_gym.envs.base_text_env import BaseTextEnv  # noqa: E402
from test_qwen3_5_example import tiny_qwen  # noqa: E402

from any2rwkv.utils.eval import STANDARD_BENCHMARKS, compare_eval_reports  # noqa: E402
from examples.qwen3_5 import modeling  # noqa: E402
from examples.qwen3_5.modeling import (  # noqa: E402
    Qwen35RWKVCache,
    Qwen35RWKVConfig,
    Qwen35RWKVForCausalLM,
)
from examples.qwen3_5.opd import (  # noqa: E402
    Qwen35OnPolicyDistillationExp,
    Qwen35OnPolicyDistillationTrainer,
    Qwen35RWKVInferenceEngine,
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


def test_skyrl_gym_gsm8k_rollout(student, tmp_path, monkeypatch):
    # Text prompt formatting from https://huggingface.co/Qwen/Qwen3.5-2B/blob/main/chat_template.jinja
    template = (
        r"{% for m in messages %}{{ '<|im_start|>' ~ m.role ~ '\n' ~ (m.content | trim) "
        r"~ '<|im_end|>\n' }}{% endfor %}"
        r"{% if add_generation_prompt %}{{ '<|im_start|>assistant\n<think>\n' }}"
        r"{% if enable_thinking is not true %}{{ '\n</think>\n\n' }}{% endif %}{% endif %}"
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
            "generator.chat_template_kwargs": {"enable_thinking": True},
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
        prompt = tokenizer.encode(
            "<|im_start|>user\nquestion<|im_end|>\n<|im_start|>assistant\n<think>\n",
            add_special_tokens=False,
        )
        assert result["prompt_token_ids"] == [prompt]
        assert await engine.render_chat_completion({"json": {"messages": messages}}) == {
            "token_ids": prompt
        }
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
        torch.testing.assert_close(param.grad, ref_param.grad, msg=lambda msg: f"{name}: {msg}")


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
