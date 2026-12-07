"""Run SkyRL on-policy distillation with a Qwen3.5 teacher and recurrent rollouts."""

import argparse
import asyncio
import json
import time
from collections.abc import Mapping
from copy import deepcopy
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
import ray
import torch
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
from safetensors import safe_open
from skyrl.backends.skyrl_train.distributed.fsdp_utils import PrecisionType
from skyrl.backends.skyrl_train.inference_servers.base import (
    InferenceEngineInput,
    InferenceEngineInterface,
    InferenceEngineOutput,
)
from skyrl.backends.skyrl_train.inference_servers.engine_utils import get_vllm_sampling_params
from skyrl.backends.skyrl_train.inference_servers.utils import resolve_policy_model_name
from skyrl.backends.skyrl_train.training_batch import TrainingInputBatch
from skyrl.backends.skyrl_train.utils.ppo_utils import register_advantage_estimator
from skyrl.backends.skyrl_train.workers.fsdp.fsdp_worker import FSDPPolicyWorkerBase
from skyrl.backends.skyrl_train.workers.worker_dispatch import WorkerDispatch
from skyrl.train.config import SkyRLTrainConfig
from skyrl.train.entrypoints.main_base import BasePPOExp
from skyrl.train.trainer import RayPPOTrainer
from skyrl.train.utils import initialize_ray, validate_cfg
from skyrl.utils.tok import get_tokenizer
from transformers import AutoConfig
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME, SAFE_WEIGHTS_NAME

from any2rwkv.utils.eval import STANDARD_BENCHMARKS

from .convert import load_source
from .eval import _flash_prefill, evaluate_qwen35
from .modeling import Qwen35RWKVForCausalLM, apply_mixed_precision, register_qwen35_rwkv


class _ErwkvRewardSpec:
    def __init__(self, env_config=None, extras=None, **kwargs):
        reward = (extras or {}).get("reward_spec") or {}
        if reward.get("ground_truth_encoding") == "json":
            decoded = reward | {"ground_truth": json.loads(reward["ground_truth"])}
            extras = extras | {"reward_spec": decoded}
        super().__init__(env_config=env_config, extras=extras, **kwargs)


def register_erwkv_envs(selectors, *, replace=True):
    """Expose the selected eRWKV text environments through SkyRL-Gym."""
    from erwkv.envs import registration as erwkv
    from skyrl_gym.envs import registration as gym
    from skyrl_gym.envs.base_text_env import BaseTextEnv

    for selector in dict.fromkeys(selectors):
        spec = erwkv.spec(selector)
        creator = spec.entry_point
        if isinstance(creator, str):
            creator = erwkv.load_env_creator(creator)
        current = gym.registry.get(selector)
        if current is not None:
            if isinstance(current.entry_point, type) and issubclass(current.entry_point, creator):
                continue
            if not replace:
                raise ValueError(f"{selector!r} is already registered in SkyRL-Gym")
        bases = (creator,) if issubclass(creator, BaseTextEnv) else (creator, BaseTextEnv)
        creator = type(creator.__name__, (_ErwkvRewardSpec, *bases), {})
        if current is not None:
            gym.deregister(selector)
        gym.register(selector, entry_point=creator, kwargs=deepcopy(spec.kwargs))


def prepare_opd_parquet(parquet_paths, output_path, *, selectors=None):
    """Combine prepared eRWKV files for one split, preserving nested reward metadata."""
    required = ("prompt", "env_class", "reward_spec", "extra_info")
    allowed = set(selectors) if selectors is not None else None
    tables = []
    for path in parquet_paths:
        table = pq.read_table(path)
        if missing := set(required).difference(table.column_names):
            raise ValueError(f"{path} is missing fields {sorted(missing)}")
        for batch in table.select(required).to_batches():
            for row in batch.to_pylist():
                prompt, selector = row["prompt"], row["env_class"]
                reward, extra = row["reward_spec"], row["extra_info"]
                if (
                    not isinstance(prompt, list)
                    or not prompt
                    or any(
                        not isinstance(message, dict)
                        or not isinstance(message.get("role"), str)
                        or not isinstance(message.get("content"), str)
                        for message in prompt
                    )
                ):
                    raise ValueError(f"{path} contains an invalid chat prompt")
                if (
                    not isinstance(selector, str)
                    or not selector
                    or (allowed is not None and selector not in allowed)
                ):
                    raise ValueError(f"{path} contains an unexpected env_class {selector!r}")
                if (
                    not isinstance(reward, dict)
                    or not isinstance(reward.get("method"), str)
                    or reward.get("ground_truth") is None
                    or not isinstance(extra, dict)
                ):
                    raise ValueError(f"{path} contains invalid reward_spec or extra_info")
        tables.append(table)
    if not any(len(table) for table in tables):
        raise ValueError("Provide at least one prepared Parquet row")
    truth_types = {table["reward_spec"].type.field("ground_truth").type for table in tables}
    if len(truth_types) > 1:
        tables = [_encode_ground_truth(table) for table in tables]
    combined = pa.concat_tables(tables, promote_options="permissive")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path.parent) as directory:
        staged = Path(directory) / output_path.name
        pq.write_table(combined, staged)
        staged.replace(output_path)
    return output_path


def _encode_ground_truth(table):
    """Preserve structured answers when a split also contains string answers."""
    rewards = table["reward_spec"]
    fields = list(rewards.type)
    index = rewards.type.get_field_index("ground_truth")
    if pa.types.is_string(fields[index].type) or pa.types.is_large_string(fields[index].type):
        return table
    fields[index] = pa.field("ground_truth", pa.large_string())
    fields.append(pa.field("ground_truth_encoding", pa.string()))
    reward_type = pa.struct(fields)
    chunks = []
    for chunk in rewards.chunks:
        rows = [
            reward
            | {
                "ground_truth": json.dumps(reward["ground_truth"], ensure_ascii=False),
                "ground_truth_encoding": "json",
            }
            for reward in chunk.to_pylist()
        ]
        chunks.append(pa.array(rows, type=reward_type))
    column = table.schema.get_field_index("reward_spec")
    return table.set_column(column, "reward_spec", pa.chunked_array(chunks, type=reward_type))


class Qwen35RWKVInferenceEngine(InferenceEngineInterface):
    """Serve token-in/token-out rollouts locally or across one Ray replica per GPU."""

    def __init__(
        self,
        model,
        tokenizer,
        *,
        device="cpu",
        dtype=None,
        model_name=None,
        sampling_params=None,
        chat_template_kwargs=None,
        start_asleep=False,
        replicas=(),
    ):
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self._model_name = model_name or str(model if isinstance(model, (str, Path)) else "rwkv")
        self._sampling_params = sampling_params or {}
        self._chat_template_kwargs = chat_template_kwargs or {}
        self._replicas = tuple(replicas)
        self._next_replica = 0
        self._sleeping = start_asleep
        self._ready = asyncio.Event()
        self._ready.set()
        if isinstance(model, (str, Path)):
            config = AutoConfig.from_pretrained(model, trust_remote_code=True)
            if dtype is not None:
                # Match the FSDP forward dtype while retaining the FP32 gauge buffer.
                config.mixed_precision_dtype = None
            model = Qwen35RWKVForCausalLM.from_pretrained(model, config=config, dtype=dtype)
        self.model = (
            None if model is None else model.eval().to("cpu" if start_asleep else self.device)
        )

    @property
    def model_name(self):
        return self._model_name

    def _render(self, messages):
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
            **self._chat_template_kwargs,
        )

    async def generate(
        self, input_batch: InferenceEngineInput, model: str | None = None
    ) -> InferenceEngineOutput:
        await self._ready.wait()
        if self._sleeping:
            raise RuntimeError("Wake the rollout engine before generating")
        if model is not None and model != self.model_name:
            raise ValueError(f"Unknown rollout model {model!r}")
        token_ids = input_batch.get("prompt_token_ids")
        prompts = input_batch.get("prompts")
        if (token_ids is None) == (prompts is None):
            raise ValueError("Provide exactly one of prompts or prompt_token_ids")
        if token_ids is None:
            token_ids = [self._render(prompt) for prompt in prompts]
        options = self._sampling_params | (input_batch.get("sampling_params") or {})
        if self._replicas and token_ids:
            count = min(len(self._replicas), len(token_ids))
            start = self._next_replica
            self._next_replica = (start + count) % len(self._replicas)
            outputs = await asyncio.gather(
                *(
                    self._replicas[(start + i) % len(self._replicas)].generate.remote(
                        {"prompt_token_ids": token_ids[i::count], "sampling_params": options}
                    )
                    for i in range(count)
                )
            )
            return {
                key: None
                if rows is None
                else [outputs[i % count][key][i // count] for i in range(len(token_ids))]
                for key, rows in outputs[0].items()
            }
        return self._generate(token_ids, options)

    @torch.no_grad()
    def _generate(self, prompts, options):
        response_ids = [[] for _ in prompts]
        response_logprobs = [[] for _ in prompts]
        reasons = ["length"] * len(prompts)
        max_tokens = options.get("max_tokens", 1024)
        temperature = options.get("temperature", 1.0)
        top_k, top_p = options.get("top_k", -1), options.get("top_p", 1.0)
        min_p = options.get("min_p", 0.0)
        min_tokens = options.get("min_tokens", 0)
        if max_tokens < 0 or temperature < 0 or not 0 < top_p <= 1 or not 0 <= min_p <= 1:
            raise ValueError("Invalid rollout sampling parameters")
        if any(not prompt for prompt in prompts):
            raise ValueError("Rollout prompts must contain at least one token")
        if prompts and max_tokens:
            stops = set(options.get("stop_token_ids") or ())
            eos = options.get("eos_token_id", self.model.generation_config.eos_token_id)
            if eos is None:
                eos = self.tokenizer.eos_token_id
            if eos is not None and not options.get("ignore_eos", False):
                stops.update([eos] if isinstance(eos, int) else eos)
            stop_strings = options.get("stop") or ()
            if isinstance(stop_strings, str):
                stop_strings = (stop_strings,)
            pad = self.tokenizer.pad_token_id or 0
            width = max(map(len, prompts))
            context = torch.tensor(
                [[pad] * (width - len(ids)) + ids for ids in prompts], device=self.device
            )
            mask = (
                torch.arange(width, device=self.device)
                >= torch.tensor([width - len(ids) for ids in prompts], device=self.device)[:, None]
            )
            cache = _flash_prefill(self.model, context, mask)
            inputs = context if cache is None else context[:, -1:].contiguous()
            for step in range(max_tokens):
                output = self.model(input_ids=inputs, cache=cache, use_cache=True, logits_to_keep=1)
                cache = output.cache
                logits = output.logits[:, -1].float()
                sampling_logits = logits
                if step + 1 < min_tokens and stops:
                    sampling_logits = logits.clone()
                    sampling_logits[:, sorted(stops)] = -torch.inf
                inputs = _sample(sampling_logits, temperature, top_k, top_p, min_p)
                # Score the sampled token under the full model distribution.
                logprobs = logits.log_softmax(-1).gather(-1, inputs)
                for row, (token, logprob) in enumerate(
                    zip(inputs.flatten().tolist(), logprobs.flatten().tolist(), strict=True)
                ):
                    if reasons[row] == "stop":
                        continue
                    response_ids[row].append(token)
                    response_logprobs[row].append(logprob)
                    text = (
                        self.tokenizer.decode(response_ids[row], skip_special_tokens=True)
                        if stop_strings and token not in stops
                        else ""
                    )
                    if step + 1 >= min_tokens and (
                        token in stops or any(stop in text for stop in stop_strings)
                    ):
                        reasons[row] = "stop"
                if all(reason == "stop" for reason in reasons):
                    break
        return InferenceEngineOutput(
            responses=self.tokenizer.batch_decode(response_ids, skip_special_tokens=True),
            response_ids=response_ids,
            response_logprobs=response_logprobs,
            stop_reasons=reasons,
            prompt_logprobs=None,
            rollout_expert_indices=None,
            rollout_sample_support=None,
        )

    async def _call_replicas(self, method, *args):
        results = await asyncio.gather(
            *(getattr(actor, method).remote(*args) for actor in self._replicas),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result

    async def sleep(self):
        await self._call_replicas("sleep")
        if self.model is not None and not self._sleeping and self.device.type == "cuda":
            self.model.to("cpu")
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()
        self._sleeping = True

    async def wake_up(self, tags=None):
        await self._call_replicas("wake_up", tags)
        if self.model is not None and self._sleeping:
            self.model.to(self.device)
        self._sleeping = False

    async def update_named_weights(self, request):
        """Copy a state dict or a local Hugging Face safetensors checkpoint."""
        if self._replicas:
            await self._call_replicas("update_named_weights", ray.put(request))
        elif isinstance(request, (str, Path)) or "checkpoint_path" in request:
            path = request["checkpoint_path"] if isinstance(request, Mapping) else request
            self._load_checkpoint(Path(path))
        else:
            self.model.load_state_dict(dict(request.get("state_dict", request)))

    @torch.no_grad()
    def _load_checkpoint(self, path):
        index = path / SAFE_WEIGHTS_INDEX_NAME
        if index.is_file():
            filenames = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        else:
            filenames = [SAFE_WEIGHTS_NAME]
        targets = self.model.state_dict()
        shapes = {}
        for filename in filenames:
            with safe_open(path / filename, framework="pt") as shard:
                shapes.update({name: shard.get_slice(name).get_shape() for name in shard.keys()})
        # Hugging Face omits duplicate tied weights from safetensors.
        tied = self.model.all_tied_weights_keys
        missing = (
            targets.keys()
            - shapes.keys()
            - {name for name, source in tied.items() if source in shapes}
        )
        unexpected = shapes.keys() - targets.keys()
        mismatched = {
            name
            for name in shapes.keys() & targets.keys()
            if tuple(shapes[name]) != targets[name].shape
        }
        if missing or unexpected or mismatched:
            raise ValueError(
                f"Checkpoint weights differ. Missing {missing}, unexpected {unexpected}, "
                f"shape mismatch {mismatched}"
            )
        for filename in filenames:
            with safe_open(path / filename, framework="pt") as shard:
                for name in shard.keys():
                    targets[name].copy_(shard.get_tensor(name))

    async def pause_generation(self):
        self._ready.clear()
        await self._call_replicas("pause_generation")

    async def resume_generation(self):
        await self._call_replicas("resume_generation")
        self._ready.set()

    async def teardown(self):
        await self._call_replicas("teardown")
        for replica in self._replicas:
            ray.kill(replica)
        self._replicas = ()
        await self.sleep()
        self.model = None

    async def reset_prefix_cache(self, reset_running_requests=False):
        pass

    async def finish_session(self, session_id):
        pass

    async def get_world_size(self):
        return (len(self._replicas) or 1, 1)

    def get_endpoint_url(self):
        raise NotImplementedError("Route A runs in process and through Ray RPC")

    async def load_lora_adapter(self, lora_name, lora_path):
        raise NotImplementedError("Route A synchronizes full model weights")

    async def render_chat_completion(self, request_payload):
        request = request_payload["json"]
        return {"token_ids": self._render(request["messages"])}

    async def chat_completion(self, request_payload):
        return await self._complete(request_payload["json"], chat=True)

    async def completion(self, request_payload):
        return await self._complete(request_payload["json"], chat=False)

    async def _complete(self, request, *, chat):
        prompts = (
            [self._render(request["messages"])]
            if chat
            else [self.tokenizer.encode(request["prompt"], add_special_tokens=False)]
        )
        output = await self.generate(
            {"prompt_token_ids": prompts, "sampling_params": request}, model=request.get("model")
        )
        choices = [
            {
                "index": index,
                "finish_reason": reason,
                **(
                    {"message": {"role": "assistant", "content": response}}
                    if chat
                    else {"text": response}
                ),
            }
            for index, (response, reason) in enumerate(
                zip(output["responses"], output["stop_reasons"], strict=True)
            )
        ]
        return {"model": self.model_name, "choices": choices}


def _sample(logits, temperature, top_k, top_p, min_p):
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    scores = logits / temperature
    if 0 < top_k < scores.shape[-1]:
        scores, indices = scores.topk(top_k, dim=-1)
    elif top_p < 1:
        scores, indices = scores.sort(dim=-1, descending=True)
    else:
        indices = None
    probs = scores.softmax(dim=-1)
    if top_p < 1:
        probs.masked_fill_(probs.cumsum(dim=-1) - probs >= top_p, 0)
    if min_p > 0:
        probs.masked_fill_(probs < min_p * probs.amax(dim=-1, keepdim=True), 0)
    selected = torch.multinomial(probs, 1)
    return selected if indices is None else indices.gather(-1, selected)


@register_advantage_estimator("no_op")
def compute_no_op_advantage(token_level_rewards, **kwargs):
    return token_level_rewards, token_level_rewards


class _OPDWorkerDispatch(WorkerDispatch):
    """Use SkyRL's collective HF export as the rollout weight handoff."""

    def init_weight_sync_state(self, inference_engine_client):
        # SkyRL's default method initializes vLLM's transfer engine on each policy worker.
        self.set_inference_engine_client(inference_engine_client)

    async def save_weights_for_sampler(self, model_id=None):
        client = self._inference_engine_client
        start = time.perf_counter()
        ckpt_path = Path(self.cfg.trainer.ckpt_path)
        ckpt_path.mkdir(parents=True, exist_ok=True)
        if self.colocate_all:
            await client.sleep()
        with TemporaryDirectory(prefix="opd-sync-", dir=ckpt_path) as directory:
            export = str(Path(directory).resolve() / "policy")
            try:
                self.save_hf_model("policy", export, tokenizer=None)
            finally:
                if self.colocate_all:
                    self._finish_weight_sync()
                    self.empty_cache("policy")
            await client.update_named_weights({"checkpoint_path": export})
        if self.colocate_all:
            await client.wake_up()
        self.last_weight_sync_seconds = time.perf_counter() - start


class _OPDPolicyWorker(FSDPPolicyWorkerBase):
    def init_model(self, *args, **kwargs):
        register_qwen35_rwkv()
        return super().init_model(*args, **kwargs)


class Qwen35OnPolicyDistillationTrainer(RayPPOTrainer):
    @torch.no_grad()
    def apply_reward_kl_penalty(self, data: TrainingInputBatch) -> TrainingInputBatch:
        mask = data["loss_mask"]
        reverse_kl = (data["action_log_probs"] - data["base_action_log_probs"]) * mask
        rewards = -reverse_kl
        data["rewards"] = rewards
        mean = (reverse_kl.sum() / mask.sum().clamp_min(1)).item()
        self.all_metrics.update({"opd/reverse_kl_mean": mean, "opd/reward_mean": -mean})
        return data

    def build_models(self, PolicyWorker, CriticWorker, RefWorker):
        super().build_models(ray.remote(num_gpus=1)(_OPDPolicyWorker), CriticWorker, RefWorker)
        self.dispatch = _OPDWorkerDispatch(
            self.cfg,
            self.policy_model,
            self.critic_model,
            self.ref_model,
            self.inference_engine_client,
        )
        if self.colocate_all:
            self.dispatch.mark_all_offloaded()


class Qwen35OnPolicyDistillationExp(BasePPOExp):
    def __init__(self, cfg, *, rollout_device="cuda"):
        self.cfg = cfg
        self.rollout_device = rollout_device
        self.tokenizer = get_tokenizer(
            cfg.trainer.ref.model.path, trust_remote_code=True, use_fast=True, padding_side="left"
        )
        self.train_dataset = self.get_train_dataset()
        self.eval_dataset = self.get_eval_dataset()
        self.colocate_pg = self.get_colocate_pg()
        self._server_groups = None
        self._prefill_server_groups = None
        self._decode_server_groups = None
        self._inference_router = None

    def get_colocate_pg(self, **kwargs):
        if self.rollout_device == "cpu":
            return None
        return super().get_colocate_pg(**kwargs)

    def get_generator(self, cfg, tokenizer, inference_engine_client):
        from erwkv.envs import registration as erwkv
        from skyrl_gym.envs import registration as gym

        selectors = {
            selector
            for dataset in (self.train_dataset, self.eval_dataset)
            if dataset is not None and "env_class" in dataset.dataframe.column_names
            for selector in dataset.dataframe.unique("env_class")
            if selector is not None
        }
        if cfg.environment.env_class:
            selectors.add(cfg.environment.env_class)
        if unknown := selectors - erwkv.registry.keys() - gym.registry.keys():
            raise ValueError(f"Unknown environment selectors: {sorted(unknown)}")
        register_erwkv_envs(selectors & erwkv.registry.keys())
        return super().get_generator(cfg, tokenizer, inference_engine_client)

    def get_trainer(self, **kwargs):
        return Qwen35OnPolicyDistillationTrainer(**kwargs)

    def get_inference_client(self):
        cfg = self.cfg
        placement = cfg.trainer.placement
        engine_cfg = cfg.generator.inference_engine
        options = {
            "model_name": resolve_policy_model_name(cfg),
            "sampling_params": get_vllm_sampling_params(cfg.generator.sampling_params),
            "chat_template_kwargs": dict(cfg.generator.chat_template_kwargs),
            "start_asleep": placement.colocate_all,
        }
        checkpoint = cfg.trainer.policy.model.path
        precision = cfg.trainer.policy.fsdp_config.mixed_precision
        dtype = torch.bfloat16 if cfg.trainer.bf16 else torch.float32
        if precision is not None:
            dtype = PrecisionType.to_dtype(precision.param_dtype)
        if self.rollout_device == "cpu":
            return Qwen35RWKVInferenceEngine(checkpoint, self.tokenizer, dtype=dtype, **options)

        actor_type = ray.remote(Qwen35RWKVInferenceEngine)
        replicas = []
        for index in range(engine_cfg.num_engines):
            resources = {"num_gpus": 1, "num_cpus": 1}
            if self.colocate_pg is not None:
                resources = {
                    "num_gpus": 0.2,
                    "num_cpus": 0.2,
                    "scheduling_strategy": PlacementGroupSchedulingStrategy(
                        placement_group=self.colocate_pg.pg,
                        placement_group_bundle_index=self.colocate_pg.reordered_bundle_indices[
                            index
                        ],
                    ),
                }
            replicas.append(
                actor_type.options(**resources).remote(
                    checkpoint, self.tokenizer, device="cuda", dtype=dtype, **options
                )
            )
        return Qwen35RWKVInferenceEngine(None, self.tokenizer, replicas=replicas, **options)


def build_opd_config(student_path, teacher_path, train_data, *, val_data=(), gpus=1, overrides=()):
    """Build the pinned SkyRL FSDP configuration for Route A."""
    config = {
        "data.train_data": [str(path) for path in train_data],
        "data.val_data": [str(path) for path in val_data],
        "trainer.policy.model.path": str(student_path),
        "trainer.ref.model.path": str(teacher_path),
        "trainer.strategy": "fsdp",
        "trainer.bf16": True,
        "trainer.flash_attn": False,
        "trainer.policy.model_config_kwargs": {"mixed_precision_dtype": None},
        "trainer.ref.language_model_only": True,
        "trainer.remove_microbatch_padding": False,
        "trainer.algorithm.advantage_estimator": "no_op",
        "trainer.algorithm.policy_loss_type": "importance_sampling",
        "trainer.algorithm.use_kl_in_reward": True,
        "trainer.algorithm.use_kl_loss": False,
        "trainer.placement.policy_num_gpus_per_node": gpus,
        "trainer.placement.ref_num_gpus_per_node": gpus,
        "trainer.train_batch_size": gpus,
        "trainer.policy_mini_batch_size": gpus,
        "trainer.logger": "console",
        "trainer.resume_mode": "none",
        "trainer.ckpt_path": "opd-output/checkpoints",
        "trainer.export_path": "opd-output/exports",
        "trainer.log_path": "opd-output/logs",
        "trainer.hf_save_interval": 100,
        "generator.batched": False,
        "generator.n_samples_per_prompt": 1,
        "generator.chat_template_kwargs": {},
        "generator.use_cache_salt": False,
        "generator.inference_engine.num_engines": gpus,
        "generator.inference_engine.enable_ray_prometheus_stats": False,
        # The pinned trainer only recognizes the vLLM sampling parameter schema.
        "generator.inference_engine.backend": "vllm",
        "generator.inference_engine.weight_sync_backend": "checkpoint",
    }
    if isinstance(overrides, Mapping):
        return SkyRLTrainConfig.from_cli_overrides(config | dict(overrides))
    args = [f"{key}={json.dumps(value)}" for key, value in config.items()]
    return SkyRLTrainConfig.from_cli_overrides([*args, *overrides])


def check_downstream_gate(comparison_report, max_degradation=0.05):
    """Require a finite signed score change above the floor for every standard suite."""
    suites = comparison_report.get("benchmarks", {})
    floor = -Decimal(str(max_degradation))
    for name in STANDARD_BENCHMARKS:
        if name not in suites:
            return False
        row = suites[name]
        before, after = Decimal(str(row["source"])), Decimal(str(row["converted"]))
        if not before.is_finite() or not after.is_finite() or after - before <= floor:
            return False
    return True


def _run_experiment(cfg):
    exp = Qwen35OnPolicyDistillationExp(cfg)
    exp.run()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="Train a converted checkpoint with upstream SkyRL FSDP")
    train.add_argument("--student", required=True)
    train.add_argument("--teacher", required=True)
    train.add_argument("--train-data", nargs="+", required=True)
    train.add_argument("--val-data", nargs="*", default=[])
    train.add_argument("--gpus", type=int, default=1)
    train.add_argument("overrides", nargs="*", metavar="key=value")

    prepare = sub.add_parser("prepare", help="Assemble prepared eRWKV Parquet files for a split")
    prepare.add_argument("output", type=Path)
    prepare.add_argument("inputs", nargs="+", type=Path)

    evaluate = sub.add_parser(
        "evaluate", help="Check an exported checkpoint against all six suites"
    )
    evaluate.add_argument("teacher")
    evaluate.add_argument("student")
    evaluate.add_argument("output", type=Path)
    evaluate.add_argument("--samples-per-suite", type=int, default=500)
    evaluate.add_argument("--batch-size", type=int, default=1)
    evaluate.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    evaluate.add_argument("--teacher-device")
    evaluate.add_argument("--max-degradation", type=float, default=0.05)
    evaluate.add_argument("--confirm-run-code", action="store_true")
    args = parser.parse_args()

    if args.command == "prepare":
        prepare_opd_parquet(args.inputs, args.output)
    elif args.command == "evaluate":
        if not args.confirm_run_code:
            parser.error("The six-suite gate includes HumanEval and MBPP. Set --confirm-run-code.")
        teacher_device = args.teacher_device or args.device
        teacher_dtype = torch.bfloat16 if teacher_device.startswith("cuda") else torch.float32
        teacher = load_source(args.teacher, dtype=teacher_dtype).to(teacher_device)
        student = Qwen35RWKVForCausalLM.from_pretrained(args.student, dtype=None).to(args.device)
        if args.device.startswith("cuda"):
            apply_mixed_precision(student)
        else:
            student.float()
        tokenizer = get_tokenizer(args.teacher, trust_remote_code=True, padding_side="left")
        report = evaluate_qwen35(
            teacher,
            student,
            source_tokenizer=tokenizer,
            output_dir=args.output,
            benchmarks=tuple(STANDARD_BENCHMARKS),
            samples_per_suite=args.samples_per_suite,
            batch_size=args.batch_size,
            confirm_run_code=args.confirm_run_code,
        )
        print(report["markdown"])
        passed = check_downstream_gate(report, max_degradation=args.max_degradation)
        print(f"OPD downstream gate {'passed' if passed else 'failed'}")
        return 0 if passed else 1
    else:
        cfg = build_opd_config(
            args.student,
            args.teacher,
            args.train_data,
            val_data=args.val_data,
            gpus=args.gpus,
            overrides=args.overrides,
        )
        validate_cfg(cfg)
        initialize_ray(cfg)
        try:
            ray.get(ray.remote(num_cpus=1)(_run_experiment).remote(cfg))
        finally:
            ray.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
