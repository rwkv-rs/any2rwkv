"""Distill a Qwen3.5 teacher on recurrent student rollouts."""

import argparse
import asyncio
import importlib
import json
import math
import os
import random
import time
from collections.abc import Mapping
from copy import copy, deepcopy
from dataclasses import replace
from datetime import timedelta
from decimal import Decimal
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
import ray
import torch
import torch.distributed as dist
from ray._private import ray_constants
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
from torch.nn import functional as F
from transformers import AutoConfig
from transformers.models.rwkv.modeling_rwkv import RwkvAttention
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME, SAFE_WEIGHTS_NAME

from any2rwkv.tmix.base import HybridFrontendRwkvAttention
from any2rwkv.utils.eval import STANDARD_BENCHMARKS
from any2rwkv.utils.protocols import distill_lr_schedule

from .convert import (
    _decoder_states,
    _gqa_recall,
    _load_calibration_tokens,
    _load_global_kl_target,
    _on_primary,
    load_source,
)
from .eval import _flash_prefill, evaluate_qwen35
from .modeling import (
    Qwen35RWKVConfig,
    Qwen35RWKVForCausalLM,
    _DecodeGraph,
    apply_mixed_precision,
    register_qwen35_rwkv,
)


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


def _checkpoint_shards(path):
    index = path / SAFE_WEIGHTS_INDEX_NAME
    if index.is_file():
        return sorted(set(json.loads(index.read_text())["weight_map"].values()))
    return [SAFE_WEIGHTS_NAME]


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
        self._decode_graph = None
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
        repetition_penalty = options.get("repetition_penalty", 1.0)
        min_tokens = options.get("min_tokens", 0)
        if (
            max_tokens < 0 or not 0 <= temperature < math.inf or not 0 < top_p <= 1
            or not 0 <= min_p <= 1 or not 0 < repetition_penalty < math.inf
        ):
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
            seen = None
            if repetition_penalty != 1.0:
                seen = torch.zeros(
                    (len(prompts), self.model.config.vocab_size),
                    dtype=torch.bool, device=self.device,
                )
                # Replace left padding with an actual prompt token before marking the history.
                seen.scatter_(1, torch.where(mask, context, context[:, -1:]), True)

            def sample(logits):
                if seen is not None:
                    penalized = torch.where(
                        logits < 0, logits * repetition_penalty, logits / repetition_penalty,
                    )
                    logits = torch.where(seen, penalized, logits)
                tokens = _sample(
                    logits, temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p,
                )
                if seen is not None:
                    seen.scatter_(1, tokens, True)
                return tokens

            if not stop_strings:
                response_ids, response_logprobs, reasons = self._generate_tokens(
                    inputs, cache, sample, stops, min_tokens, max_tokens
                )
            else:
                for step in range(max_tokens):
                    output = self.model(
                        input_ids=inputs, cache=cache, use_cache=True, logits_to_keep=1
                    )
                    cache = output.cache
                    logits = output.logits[:, -1].float()
                    sampling_logits = logits
                    if step + 1 < min_tokens and stops:
                        sampling_logits = logits.clone()
                        sampling_logits[:, sorted(stops)] = -torch.inf
                    inputs = sample(sampling_logits)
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
                            if token not in stops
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

    def _generate_tokens(
        self,
        inputs,
        cache,
        sample,
        stops,
        min_tokens,
        max_tokens,
        *,
        repeat_block_size=32,
        repeat_max_count=2,
        repeat_check_interval=256,
    ):
        batch, device = inputs.shape[0], inputs.device
        sampled_ids = torch.empty((batch, max_tokens), dtype=torch.long, device=device)
        sampled_logprobs = torch.empty((batch, max_tokens), dtype=torch.float32, device=device)
        eos_stopped = torch.zeros(batch, dtype=torch.bool, device=device)
        finished = torch.zeros(batch, dtype=torch.bool, device=device)
        lengths = torch.full((batch,), max_tokens, dtype=torch.long, device=device)
        stop_ids = torch.tensor(sorted(stops), dtype=torch.long, device=device)
        check_interval = 64 if inputs.is_cuda else 1
        detect_loops = (
            repeat_block_size > 0
            and max_tokens >= repeat_block_size * (repeat_max_count + 1)
        )
        loop_stride = max(1, repeat_block_size // 2)
        seen_blocks = [{} for _ in range(batch)] if detect_loops else None
        checked_pos = [0] * batch if detect_loops else None
        graph = None
        if self._decode_graph is not None and self._decode_graph.inputs.shape[0] != batch:
            self._decode_graph = None

        for step in range(1, max_tokens + 1):
            if step == 2:
                graph = self._decode_graph = _DecodeGraph.prepare(
                    self.model, inputs, cache, self._decode_graph, reuse_cache=True,
                )
                if graph is not None:
                    cache = None
            if graph is None:
                output = self.model(input_ids=inputs, cache=cache, use_cache=True, logits_to_keep=1)
                cache = output.cache
                logits = output.logits[:, -1].float()
                del output
            else:
                logits = graph(inputs)[:, -1].float()

            sampling_logits = logits
            if step < min_tokens and stops:
                sampling_logits = logits.clone().index_fill_(1, stop_ids, -torch.inf)
            inputs = sample(sampling_logits)
            logprobs = logits.log_softmax(-1).gather(-1, inputs)
            sampled_ids[:, step - 1] = inputs[:, 0]
            sampled_logprobs[:, step - 1] = logprobs[:, 0]
            if step >= min_tokens and stops:
                newly_stopped = (inputs == stop_ids).any(dim=1) & ~finished
                lengths.masked_fill_(newly_stopped, step)
                eos_stopped |= newly_stopped
                finished |= newly_stopped
            if (
                detect_loops
                and step >= max(min_tokens, repeat_block_size * (repeat_max_count + 1))
                and (step % repeat_check_interval == 0 or step == max_tokens)
            ):
                active_done = finished.tolist()
                start_col = min(
                    (checked_pos[row] for row in range(batch) if not active_done[row]),
                    default=step,
                )
                if start_col + repeat_block_size <= step:
                    window = sampled_ids[:, start_col:step].tolist()
                    newly_looped = []
                    for row in range(batch):
                        if active_done[row]:
                            continue
                        row_tokens = window[row]
                        pos = checked_pos[row]
                        counts = seen_blocks[row]
                        cutoff = None
                        while pos + repeat_block_size <= step:
                            offset = pos - start_col
                            key = tuple(row_tokens[offset : offset + repeat_block_size])
                            count = counts.get(key, 0) + 1
                            counts[key] = count
                            if count > repeat_max_count:
                                cutoff = pos
                                break
                            pos += loop_stride
                        checked_pos[row] = pos
                        if cutoff is not None:
                            newly_looped.append((row, max(min_tokens, cutoff)))
                    if newly_looped:
                        for row, cutoff in newly_looped:
                            lengths[row] = cutoff
                            finished[row] = True
            if (
                step < max_tokens
                and (
                    (step >= min_tokens and stops and step % check_interval == 0)
                    or (detect_loops and step % repeat_check_interval == 0)
                )
                and finished.all().item()
            ):
                break

        rows, scores, ends, stopped = (
            tensor.to("cpu", non_blocking=inputs.is_cuda)
            for tensor in (sampled_ids[:, :step], sampled_logprobs[:, :step], lengths, eos_stopped)
        )
        if inputs.is_cuda:
            torch.cuda.current_stream(device).synchronize()
        ends = ends.tolist()
        return (
            [row[:end] for row, end in zip(rows.tolist(), ends, strict=True)],
            [row[:end] for row, end in zip(scores.tolist(), ends, strict=True)],
            ["stop" if value else "length" for value in stopped.tolist()],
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
            self._decode_graph = None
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
        filenames = _checkpoint_shards(path)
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


def compute_no_op_advantage(token_level_rewards, **kwargs):
    return token_level_rewards, token_level_rewards


# The -m launcher imports this module by name before starting Ray.
if __name__ != "__main__":
    compute_no_op_advantage = register_advantage_estimator("no_op")(compute_no_op_advantage)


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


_HYBRID_NATIVE_PARAMS = frozenset({
    "g1", "g2", "q_norm.weight", "k_norm.weight",
    "r_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight",
    "x_r", "x_k", "x_v", "x_g",
})
_RWKV_DECAY_PARAMS = frozenset({
    "w0", "w1", "w2", "a0", "a1", "a2", "k_k", "k_a",
})


def _set_rwkv_trainable(model, *, freeze_norms=False, projection_lr_scale=1.0, include_gdn=False):
    model.requires_grad_(False)
    model.model.norm.requires_grad_(not freeze_norms)
    for layer in model.model.layers:
        layer.input_layernorm.requires_grad_(not freeze_norms)
        layer.post_attention_layernorm.requires_grad_(not freeze_norms)
        if isinstance(layer.tmix, RwkvAttention):
            layer.tmix.requires_grad_(True)
            if isinstance(layer.tmix, HybridFrontendRwkvAttention) and projection_lr_scale < 1.0:
                frozen = _HYBRID_NATIVE_PARAMS if projection_lr_scale == 0.0 else {"g2"}
                for name, param in layer.tmix.named_parameters():
                    if name in frozen:
                        param.requires_grad_(False)
        elif include_gdn:
            layer.tmix.requires_grad_(True)


class _OPDRwkvPolicyWorker(_OPDPolicyWorker):
    def init_model(self, *args, **kwargs):
        # Preserve parameter identity through SkyRL's move to meta and sharded reload.
        swap = torch.__future__.get_swap_module_params_on_conversion()
        torch.__future__.set_swap_module_params_on_conversion(True)
        try:
            super().init_model(*args, **kwargs)
        finally:
            torch.__future__.set_swap_module_params_on_conversion(swap)
        model = self.model.model
        tied = model.lm_head.weight is model.model.embed_tokens.weight
        if model.config.tie_word_embeddings and not tied:
            raise RuntimeError("OPD FSDP initialization broke the embedding and LM head tie")

    def _seq_parallel_monkey_patch(self, model, use_parent_class=False):
        # SkyRL invokes this hook after HF loading and before FSDP2 and AdamW setup.
        _set_rwkv_trainable(model)

        # SkyRL loads full-parameter policies in FP32. Keep frozen tensors in their
        # original storage dtype so the FSDP2 export preserves their checkpoint bytes.
        frozen = {
            name: param for name, param in model.named_parameters() if not param.requires_grad
        }
        path = Path(model.name_or_path)
        for filename in _checkpoint_shards(path):
            with safe_open(path / filename, framework="pt") as shard:
                for name in frozen.keys() & shard.keys():
                    frozen[name].data = shard.get_tensor(name)
        return super()._seq_parallel_monkey_patch(model, use_parent_class)


def _rollout_metrics(lengths, max_length, natural_stop=None):
    lengths = lengths.double()
    at_cap = lengths >= max_length
    p50, p90 = torch.quantile(lengths, lengths.new_tensor([0.5, 0.9])).tolist()
    metrics = {
        "opd/response_len_p50": p50,
        "opd/response_len_p90": p90,
        "opd/response_len_max": lengths.max().item(),
        "opd/length_hit_rate": at_cap.double().mean().item(),
    }
    if natural_stop is None:
        metrics["opd/natural_stop_rate"] = (~at_cap).double().mean().item()
    else:
        metrics["opd/natural_stop_rate"] = natural_stop.double().mean().item()
        early_loop = (lengths > 0) & ~at_cap & ~natural_stop
        metrics["opd/early_loop_stop_rate"] = early_loop.double().mean().item()
    return metrics


class Qwen35OnPolicyDistillationTrainer(RayPPOTrainer):
    def __init__(self, *args, train_scope="all", **kwargs):
        self.train_scope = train_scope
        super().__init__(*args, **kwargs)

    @torch.no_grad()
    def apply_reward_kl_penalty(self, data: TrainingInputBatch) -> TrainingInputBatch:
        mask = data["loss_mask"]
        reverse_kl = (data["action_log_probs"] - data["base_action_log_probs"]) * mask
        data["rewards"] = -reverse_kl
        mean = (reverse_kl.sum() / mask.sum().clamp_min(1)).item()
        metrics = {"opd/reverse_kl_mean": mean, "opd/reward_mean": -mean}
        lengths = data.get("response_mask", mask).sum(dim=-1)
        if lengths.numel():
            natural_stop = None
            eos = getattr(getattr(self, "tokenizer", None), "eos_token_id", None)
            if "sequences" in data and eos is not None:
                # SkyRL left-pads full trajectories and right-aligns the responses.
                last_tokens = data["sequences"][:, -1]
                eos_ids = last_tokens.new_tensor([eos] if isinstance(eos, int) else eos)
                natural_stop = (lengths > 0) & torch.isin(last_tokens, eos_ids)
            max_length = self.cfg.generator.sampling_params.max_generate_length
            metrics.update(_rollout_metrics(lengths, max_length, natural_stop))
        self.all_metrics.update(metrics)
        return data

    def build_models(self, PolicyWorker, CriticWorker, RefWorker):
        worker = _OPDRwkvPolicyWorker if self.train_scope == "rwkv" else _OPDPolicyWorker
        super().build_models(ray.remote(num_gpus=1)(worker), CriticWorker, RefWorker)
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
    def __init__(self, cfg, *, rollout_device="cuda", train_scope="all"):
        if train_scope not in ("all", "rwkv"):
            raise ValueError(f"Unknown OPD train scope {train_scope!r}")
        self.cfg = cfg
        self.rollout_device = rollout_device
        self.train_scope = train_scope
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
        if cfg.generator.batched and cfg.generator.chat_template_kwargs:
            # SkyRL's batched path tokenizes directly and rejects kwargs in its config.
            tokenizer = copy(tokenizer)
            tokenizer.apply_chat_template = partial(
                tokenizer.apply_chat_template, **cfg.generator.chat_template_kwargs
            )
            cfg = replace(cfg, generator=replace(cfg.generator, chat_template_kwargs={}))
        return super().get_generator(cfg, tokenizer, inference_engine_client)

    def get_trainer(self, **kwargs):
        return Qwen35OnPolicyDistillationTrainer(train_scope=self.train_scope, **kwargs)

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


def _run_experiment(cfg, train_scope="all"):
    exp = Qwen35OnPolicyDistillationExp(cfg, train_scope=train_scope)
    exp.run()


def _trim_repetition_loop(tokens, *, block_size=32):
    """Trim a rollout right before the first repeated n-gram block begins."""
    if len(tokens) <= block_size:
        return tokens
    seen = set()
    for pos in range(len(tokens) - block_size + 1):
        block = tuple(tokens[pos : pos + block_size])
        if block in seen:
            return tokens[:pos]
        seen.add(block)
    return tokens


@torch.no_grad()
def _gkd_token_kl(
    t_hidden, s_hidden, t_weight, s_weight, chunk_size, *, backward=False, reverse_kl_weight=0.0,
):
    """Score every vocabulary entry and optionally differentiate the student LM head."""
    token_kl = s_hidden.new_empty(len(s_hidden), dtype=torch.float32)
    entropy = s_hidden.new_zeros(2, dtype=torch.float64)
    hidden_grad = torch.empty_like(s_hidden) if backward else None
    head_grad = torch.zeros_like(s_weight) if backward and s_weight.requires_grad else None
    for start in range(0, len(s_hidden), chunk_size):
        part = slice(start, start + chunk_size)
        t_chunk = t_hidden[part].to(t_weight.dtype)
        s_chunk = s_hidden[part].to(s_weight.dtype)
        t_logp = F.linear(t_chunk, t_weight).float().log_softmax(-1)
        s_logp = F.linear(s_chunk, s_weight).float().log_softmax(-1)
        t_prob = t_logp.exp()
        fwd_kl = (t_logp - s_logp).mul_(t_prob).sum(dim=-1)
        if backward or reverse_kl_weight > 0.0:
            s_prob = s_logp.exp()
        if reverse_kl_weight > 0.0:
            log_ratio = s_logp - t_logp
            rev_kl = (log_ratio * s_prob).sum(dim=-1)
            token_kl[part] = (1.0 - reverse_kl_weight) * fwd_kl + reverse_kl_weight * rev_kl
        else:
            token_kl[part] = fwd_kl
        if backward:
            entropy[0] -= (s_logp * s_prob).sum(dim=-1).sum(dtype=torch.float64)
            entropy[1] -= (t_logp * t_prob).sum(dim=-1).sum(dtype=torch.float64)
            if reverse_kl_weight > 0.0:
                grad_f = (s_prob - t_prob).mul_(1.0 - reverse_kl_weight)
                grad_r = s_prob.mul(log_ratio - rev_kl.unsqueeze(-1)).mul_(reverse_kl_weight)
                grad_logits = grad_f.add_(grad_r).to(s_weight.dtype)
                del grad_f, grad_r, log_ratio, rev_kl
            else:
                grad_logits = s_prob.sub_(t_prob).to(s_weight.dtype)
            hidden_grad[part] = F.linear(grad_logits, s_weight.t()).to(s_hidden.dtype)
            if head_grad is not None:
                head_grad.addmm_(grad_logits.t(), s_chunk)
            del s_prob, grad_logits
        elif reverse_kl_weight > 0.0:
            del s_prob, log_ratio, rev_kl
        del t_logp, s_logp, t_prob, fwd_kl
    return token_kl, entropy, hidden_grad, head_grad


def _gkd_rollout_metrics(responses, eos, max_length, rank, world_size, device):
    # Each rank fills its own slice so the reduction preserves exact global order statistics.
    stats = torch.zeros((world_size, len(responses), 2), dtype=torch.long, device=device)
    stats[rank] = torch.tensor(
        [(len(ids), bool(ids) and ids[-1] in eos) for ids in responses], device=device
    )
    if world_size > 1:
        dist.all_reduce(stats)
    lengths, natural_stop = stats.cpu().reshape(-1, 2).T
    return _rollout_metrics(lengths, max_length, natural_stop.bool())


def _gkd_train_batch(
    teacher, student, prompts, responses, params, masters, chunk_size, world_size, device,
    *, anchors=(), anchor_weight=0.0, hidden_weight=0.0,
    layer_hidden_weight=0.0, reverse_kl_weight=0.0,
):
    counts = torch.tensor(
        [sum(map(len, responses)), sum(len(ids) - 1 for ids in anchors)], device=device,
    )
    if world_size > 1:
        dist.all_reduce(counts)
    weights = (1.0 - anchor_weight, anchor_weight)
    rev_weights = (reverse_kl_weight, 0.0)
    batches = (zip(prompts, responses, strict=True), ((ids[:1], ids[1:]) for ids in anchors))
    totals = torch.zeros((2, 5), device=device, dtype=torch.float64)
    counts = counts.tolist()
    capture = layer_hidden_weight > 0
    for batch, stats, count, weight, rev_w in zip(
        batches, totals, counts, weights, rev_weights, strict=True,
    ):
        if not count:
            continue
        # Apply each objective's global token mean before adding its gradients to the mix.
        scale = weight / count
        for prompt, response in batch:
            if not response:
                continue
            ids = torch.tensor([prompt + response[:-1]], device=device, dtype=torch.long)
            start = len(prompt) - 1
            with torch.no_grad():
                t_hidden, t_layers = _decoder_states(teacher.model, ids, capture=capture)
            s_hidden, s_layers = _decoder_states(student.model, ids, capture=capture)
            s_hidden = s_hidden[0, start:]
            t_slice = t_hidden[0, start:]
            kl, entropy, hidden_grad, head_grad = _gkd_token_kl(
                t_slice, s_hidden.detach(), teacher.lm_head.weight,
                student.lm_head.weight, chunk_size, backward=True, reverse_kl_weight=rev_w,
            )
            if hidden_weight > 0.0:
                t_f = t_slice.float()
                diff = s_hidden.detach().float() - t_f
                denom = t_f.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-6)
                stats[3] += (diff.pow(2).sum(dim=-1) / denom.squeeze(-1)).sum(dtype=torch.float64)
                hidden_grad = hidden_grad + (2.0 * hidden_weight * diff / denom).to(s_hidden.dtype)
                del t_f, diff, denom
            outputs, gradients = [s_hidden], [hidden_grad]
            if capture:
                # Match conversion's mean of decoder-layer NMSEs over the supervised span.
                # The outer accumulation divides by the global response token count.
                layer_scale = len(response) / len(s_layers)
                for s_layer, t_layer in zip(s_layers, t_layers, strict=True):
                    actual = s_layer[0, start:]
                    expected = t_layer[0, start:].float()
                    error = actual.detach().float() - expected
                    energy = expected.square().sum().clamp_min(1e-12 * expected.numel())
                    stats[4] += layer_scale * error.square().sum() / energy
                    if actual.requires_grad:
                        outputs.append(actual)
                        gradient = error * (2 * layer_hidden_weight * layer_scale / energy)
                        gradients.append(gradient.to(actual.dtype))
                del actual, expected, error, s_layer, t_layer
            del t_layers, s_layers
            if weight:
                if head_grad is not None:
                    # The LM-head contribution and the embedding path can share a parameter.
                    outputs.append(student.lm_head.weight)
                    gradients.append(head_grad)
                torch.autograd.backward(outputs, gradients)
                for param, master in zip(params, masters, strict=True):
                    if param.grad is None:
                        continue
                    if master.grad is None:
                        master.grad = torch.zeros_like(master)
                    master.grad.add_(param.grad, alpha=scale)
                    param.grad = None
            stats[0] += kl.sum(dtype=torch.float64)
            stats[1:3] += entropy
            del t_hidden, t_slice, s_hidden, hidden_grad, head_grad, outputs, gradients

    if world_size > 1:
        dist.all_reduce(totals)
    names = ("gkd/on_policy_kl", "gkd/student_entropy", "gkd/teacher_entropy")
    metrics = dict.fromkeys(names)
    if counts[0]:
        metrics.update(zip(names, (totals[0, :3] / counts[0]).tolist(), strict=True))
        if hidden_weight > 0.0:
            metrics["gkd/on_policy_hidden_nmse"] = (totals[0, 3] / counts[0]).item()
        if capture:
            metrics["gkd/on_policy_layer_hidden_nmse"] = (totals[0, 4] / counts[0]).item()
    if counts[1]:
        metrics["gkd/anchor_kl"] = (totals[1, 0] / counts[1]).item()
        if hidden_weight > 0.0:
            metrics["gkd/anchor_hidden_nmse"] = (totals[1, 3] / counts[1]).item()
        if capture:
            metrics["gkd/anchor_layer_hidden_nmse"] = (totals[1, 4] / counts[1]).item()
    if not all(math.isfinite(value) for value in metrics.values() if value is not None):
        raise FloatingPointError(f"Non-finite GKD training metrics: {metrics}")
    if not any(count and weight for count, weight in zip(counts, weights, strict=True)):
        return metrics, None
    if world_size > 1:
        active = torch.tensor([p.grad is not None for p in masters], device=device, dtype=torch.int)
        dist.all_reduce(active)
        for master, used in zip(masters, active.tolist(), strict=True):
            if used and master.grad is None:
                master.grad = torch.zeros_like(master)
    for master in masters:
        if world_size > 1 and master.grad is not None:
            dist.all_reduce(master.grad)
    grad_norm = torch.nn.utils.clip_grad_norm_(masters, 1.0, error_if_nonfinite=True)
    return metrics, grad_norm.item()


@torch.no_grad()
def _gkd_validate(teacher, student, validation, chunk_size, world_size, device):
    metrics = {}
    lengths = (2048, 4096, 8192) if validation.shape[1] >= 8192 else (2048, 4096)
    for length in lengths:
        totals = torch.zeros((2, 4), device=device, dtype=torch.float64)
        for batch in validation.split(1):
            ids = batch[:, :length].to(device=device, dtype=torch.long)
            t_hidden = teacher.model(input_ids=ids, use_cache=False).last_hidden_state
            s_hidden = student.model(input_ids=ids, use_cache=False).last_hidden_state
            kl, _, _, _ = _gkd_token_kl(
                t_hidden.flatten(0, 1), s_hidden.flatten(0, 1),
                teacher.lm_head.weight, student.lm_head.weight, chunk_size,
            )
            totals[0] += kl.reshape(-1, 4, length // 4).sum((0, 2), dtype=torch.float64)
            totals[1] += ids.numel() // 4
        if world_size > 1:
            dist.all_reduce(totals)
        prefix = f"gkd/val_kl_{length}"
        bands = (totals[0] / totals[1]).tolist()
        if not all(map(math.isfinite, bands)):
            raise FloatingPointError(f"Non-finite held-out KL at {length}: {bands}")
        metrics[prefix] = sum(bands) / len(bands)
        metrics.update({f"{prefix}_q{i}": value for i, value in enumerate(bands, start=1)})
    metrics["gkd/val_kl_4096_tail"] = metrics["gkd/val_kl_4096_q4"]
    return metrics


@torch.no_grad()
def _gkd_save(teacher, student, tokenizer, student_path, outputs, *, final=None):
    recalls = {}
    for i, layer in enumerate(student.model.layers):
        attention = getattr(teacher.model.layers[i], "self_attn", None)
        if isinstance(layer.tmix, RwkvAttention) and attention is not None:
            recall = _gqa_recall(layer.tmix, bank_width=attention.o_proj.in_features)
            key = "bank_0_recall_1024_hit_at_1"
            recalls[i] = recall[key] if key in recall else recall["recall_1024_hit_at_1"]
    accepted = all(recall >= 0.90 for recall in recalls.values())
    paths = list(outputs) if accepted else []
    if final is not None:
        paths.append(final)
    if not paths:
        return recalls, accepted

    state = student.state_dict()
    frozen = {
        name for name, param in student.named_parameters(remove_duplicate=False)
        if not param.requires_grad
    }
    if frozen:
        # Save the original tensors even when the runtime compute dtype differs from storage.
        for filename in _checkpoint_shards(student_path):
            with safe_open(student_path / filename, framework="pt") as shard:
                for name in frozen.intersection(shard.keys()):
                    state[name] = shard.get_tensor(name)
                    if student.config.tie_word_embeddings and name in {
                        "lm_head.weight", "model.embed_tokens.weight",
                    }:
                        state["lm_head.weight"] = state["model.embed_tokens.weight"] = state[name]
    for output in paths:
        student.save_pretrained(output, state_dict=state.copy())
        tokenizer.save_pretrained(output)
    return recalls, accepted


def run_on_policy_gkd(
    student_path, teacher_path, train_data, output, *, val_bin=None, steps=16, batch_per_gpu=32,
    mini_batch_per_gpu=None, max_input_length=2048, max_generate_length=16384, temperature=1.0,
    top_p=1.0, top_k=-1, min_p=0.0, repetition_penalty=1.0, lr=5e-5, projection_lr_scale=1.0,
    decay_lr_scale=1.0, gdn_lr_scale=1.0, hidden_weight=0.0,
    layer_hidden_weight=0.0, reverse_kl_weight=0.0,
    trim_loops=False, warmup_steps=2, logit_chunk_size=1024, train_scope="rwkv",
    freeze_norms=False, save_interval=4, val_interval=1, seed=42, enable_thinking=True,
    anchor_bin=None, anchor_seqs_per_gpu=16, anchor_seq_len=4096, anchor_weight=0.5, device=None,
):
    """Train on sampled student prefixes using the full teacher distribution at each position."""
    if mini_batch_per_gpu is None:
        mini_batch_per_gpu = batch_per_gpu
    sizes = (steps, batch_per_gpu, mini_batch_per_gpu, max_input_length, max_generate_length,
             logit_chunk_size, save_interval, val_interval)
    if (
        min(sizes) < 1 or warmup_steps < 0
        or mini_batch_per_gpu > batch_per_gpu or batch_per_gpu % mini_batch_per_gpu != 0
        or not (0 <= temperature < math.inf and 0 < lr < math.inf)
        or not (0 <= projection_lr_scale < math.inf and 0 <= gdn_lr_scale < math.inf)
        or not (0 <= decay_lr_scale < math.inf and 0 <= hidden_weight < math.inf)
        or not (0 <= layer_hidden_weight < math.inf and 0 <= reverse_kl_weight <= 1)
        or not (0 < top_p <= 1 and 0 <= min_p <= 1 and 0 < repetition_penalty < math.inf)
    ):
        raise ValueError("Invalid GKD batch, length, schedule, or sampling arguments")
    if train_scope not in {"rwkv", "tmix", "all"}:
        raise ValueError(f"Unknown GKD train scope: {train_scope}")
    if anchor_bin is not None and (
        anchor_seqs_per_gpu < 1 or anchor_seq_len < 2 or not (0 <= anchor_weight <= 1)
    ):
        raise ValueError("Invalid GKD anchor batch, length, or weight")
    student_path, output = Path(student_path), Path(output)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if device is None:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.set_device(device)
    initialize_dist = world_size > 1 and not dist.is_initialized()
    if initialize_dist:
        dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(minutes=120))
    if dist.is_initialized():
        rank, world_size = dist.get_rank(), dist.get_world_size()
    else:
        rank = 0

    try:
        prompts = pq.read_table(train_data, columns=["prompt"])["prompt"]
        if len(prompts) < batch_per_gpu * world_size:
            raise ValueError("GKD requires at least batch_per_gpu × world_size prompt rows")
        shard = range(rank, len(prompts), world_size)
        rng = random.Random(seed + rank)
        torch.manual_seed(seed + rank)
        validation = None
        if val_bin is not None:
            val_bin = Path(val_bin).expanduser()
            if val_bin.with_suffix(".json").is_file():
                validation = _load_calibration_tokens(val_bin)
            else:
                validation = torch.from_file(str(val_bin), size=16 * 4096, dtype=torch.int32)
                validation = validation.reshape(16, 4096)
            validation = validation[rank::world_size]
        anchor = None
        if anchor_bin is not None:
            anchor_bin = Path(anchor_bin).expanduser()
            rows = anchor_bin.stat().st_size // (4 * anchor_seq_len)
            requested = steps * world_size * anchor_seqs_per_gpu
            if rows < requested:
                raise ValueError(
                    f"GKD anchor requires {requested} distinct sequences, found {rows}"
                )
            anchor = torch.from_file(str(anchor_bin), size=rows * anchor_seq_len, dtype=torch.int32)
            anchor = anchor.reshape(rows, anchor_seq_len)
            indices = torch.tensor(random.Random(seed).sample(range(rows), requested))
            anchor_batches = indices.reshape(steps, world_size, anchor_seqs_per_gpu)[:, rank]

        dtype = torch.bfloat16 if cuda else torch.float32
        student_config = Qwen35RWKVConfig.from_pretrained(student_path)
        teacher = load_source(
            teacher_path, device=device, dtype=dtype,
            preserve_gdn_precision=bool(
                getattr(student_config, "preserve_native_gdn_precision", False)
            ),
        ).eval().requires_grad_(False)
        if train_scope in {"rwkv", "tmix"}:
            student = _load_global_kl_target(student_path, teacher, device, dtype)
            if train_scope == "tmix":
                # Detach retained GDN modules from the teacher while keeping Cmix/MoE/embed shared.
                for index, layer in enumerate(student.model.layers):
                    if not student.config.is_rwkv_layer(index):
                        layer.tmix = deepcopy(layer.tmix)
            _set_rwkv_trainable(
                student, freeze_norms=freeze_norms, projection_lr_scale=projection_lr_scale,
                include_gdn=train_scope == "tmix",
            )
        else:
            student = Qwen35RWKVForCausalLM.from_pretrained(
                student_path, config=student_config, dtype=None,
            ).to(device)
            if cuda:
                apply_mixed_precision(student)
            else:
                student.float()
            if projection_lr_scale < 1.0:
                frozen = _HYBRID_NATIVE_PARAMS if projection_lr_scale == 0.0 else {"g2"}
                for layer in student.model.layers:
                    if isinstance(layer.tmix, HybridFrontendRwkvAttention):
                        for name, param in layer.tmix.named_parameters():
                            if name in frozen:
                                param.requires_grad_(False)
        if student.config.tie_word_embeddings and (
            student.model.embed_tokens.weight is not student.lm_head.weight
        ):
            student.tie_weights()
        student.activation_checkpointing_enable(
            activation_checkpointing_kwargs={"use_reentrant": False},
        )
        # Non-reentrant checkpointing needs no gradient hook on the shared embedding.
        student.disable_input_require_grads()

        if gdn_lr_scale == 0.0:
            for index, layer in enumerate(student.model.layers):
                if not student.config.is_rwkv_layer(index):
                    layer.tmix.requires_grad_(False)
        named = [(name, param) for name, param in student.named_parameters() if param.requires_grad]
        params = [param for _, param in named]
        masters = [param.detach().to(dtype=torch.float32, copy=True) for param in params]
        native, controls, gdn_masters, main_masters = [], [], [], []
        hybrid_prefixes = (
            tuple(
                f"model.layers.{i}.tmix."
                for i, layer in enumerate(student.model.layers)
                if isinstance(layer.tmix, HybridFrontendRwkvAttention)
            )
            if 0 < projection_lr_scale < 1.0
            else ()
        )
        rwkv_prefixes = (
            tuple(
                f"model.layers.{i}.tmix."
                for i, layer in enumerate(student.model.layers)
                if isinstance(layer.tmix, RwkvAttention)
            )
            if decay_lr_scale != 1.0
            else ()
        )
        gdn_prefixes = (
            tuple(
                f"model.layers.{i}.tmix."
                for i, layer in enumerate(student.model.layers)
                if not student.config.is_rwkv_layer(i)
            )
            if gdn_lr_scale != 1.0 and gdn_lr_scale > 0.0
            else ()
        )
        for (name, _), master in zip(named, masters, strict=True):
            suffix = name.rpartition(".tmix.")[2]
            if (
                hybrid_prefixes and name.startswith(hybrid_prefixes)
                and suffix in _HYBRID_NATIVE_PARAMS
            ):
                native.append(master)
            elif (
                rwkv_prefixes and name.startswith(rwkv_prefixes)
                and suffix in _RWKV_DECAY_PARAMS
            ):
                controls.append(master)
            elif gdn_prefixes and name.startswith(gdn_prefixes):
                gdn_masters.append(master)
            else:
                main_masters.append(master)
        opt_groups = [
            group for group in (
                {"params": main_masters, "lr": lr},
                {"params": native, "lr": lr * projection_lr_scale},
                {"params": controls, "lr": lr * decay_lr_scale},
                {"params": gdn_masters, "lr": lr * gdn_lr_scale},
            )
            if group["params"]
        ]
        updates_per_step = batch_per_gpu // mini_batch_per_gpu
        optimizer = torch.optim.AdamW(opt_groups, lr=lr, weight_decay=0.0, fused=cuda)
        scheduler = distill_lr_schedule(optimizer, steps * updates_per_step, warmup_steps / steps)
        tokenizer = get_tokenizer(student_path, trust_remote_code=True, padding_side="left")
        engine = Qwen35RWKVInferenceEngine(
            student, tokenizer, device=device,
            chat_template_kwargs={"enable_thinking": enable_thinking},
        )
        sampling = {
            "max_tokens": max_generate_length, "temperature": temperature,
            "top_p": top_p, "top_k": top_k, "min_p": min_p,
            "repetition_penalty": repetition_penalty,
        }
        eos = student.generation_config.eos_token_id
        if eos is None:
            eos = tokenizer.eos_token_id
        eos = {eos} if isinstance(eos, int) else set(eos or ())

        best_kl = math.inf
        selection_metric = "gkd/val_kl_4096"
        history = []
        if validation is not None:
            baseline = _gkd_validate(
                teacher, student, validation, logit_chunk_size, world_size, device,
            )
            if "gkd/val_kl_8192" in baseline:
                selection_metric = "gkd/val_kl_8192"
            best_kl = baseline[selection_metric]
            if rank == 0:
                print(f"GKD_BASELINE {json.dumps(baseline)}", flush=True)
        for step in range(1, steps + 1):
            start = time.perf_counter()
            student.eval()
            prompt_ids = [
                engine._render(prompts[i].as_py())[-max_input_length:]
                for i in rng.sample(shard, batch_per_gpu)
            ]
            responses = engine._generate(prompt_ids, sampling)["response_ids"]
            engine._decode_graph = None
            if cuda:
                torch.cuda.empty_cache()
            metrics = _gkd_rollout_metrics(
                responses, eos, max_generate_length, rank, world_size, device,
            )
            train_responses = responses
            if trim_loops:
                train_responses = [_trim_repetition_loop(row) for row in responses]
                pairs = list(zip(train_responses, responses, strict=True))
                trim_stats = torch.tensor(
                    [
                        sum(len(t) < len(r) for t, r in pairs),
                        len(responses),
                        sum(len(r) - len(t) for t, r in pairs),
                        sum(map(len, responses)),
                    ],
                    device=device, dtype=torch.long,
                )
                if world_size > 1:
                    dist.all_reduce(trim_stats)
                trimmed_n, total_n, dropped_toks, total_toks = trim_stats.tolist()
                metrics["gkd/trimmed_rollout_rate"] = trimmed_n / max(total_n, 1)
                metrics["gkd/trimmed_token_frac"] = dropped_toks / max(total_toks, 1)
            generated = time.perf_counter()

            student.train()
            teacher.eval()  # Keep shared frozen modules in evaluation mode.
            anchors = () if anchor is None else anchor[anchor_batches[step - 1]].tolist()
            mb_metrics, grad_norms = [], []
            for mb in range(updates_per_step):
                p_start = mb * mini_batch_per_gpu
                p_end = p_start + mini_batch_per_gpu
                a_start = (mb * len(anchors)) // updates_per_step
                a_end = ((mb + 1) * len(anchors)) // updates_per_step
                part_metrics, part_grad_norm = _gkd_train_batch(
                    teacher, student, prompt_ids[p_start:p_end], train_responses[p_start:p_end],
                    params, masters, logit_chunk_size, world_size, device,
                    anchors=anchors[a_start:a_end],
                    anchor_weight=anchor_weight if anchor is not None else 0.0,
                    hidden_weight=hidden_weight, layer_hidden_weight=layer_hidden_weight,
                    reverse_kl_weight=reverse_kl_weight,
                )
                mb_metrics.append(part_metrics)
                if part_grad_norm is not None:
                    grad_norms.append(part_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    with torch.no_grad():
                        for param, master in zip(params, masters, strict=True):
                            param.copy_(master)
                    optimizer.zero_grad(set_to_none=True)
            train_metrics = {}
            for key in dict.fromkeys(k for m in mb_metrics for k in m):
                values = [m[key] for m in mb_metrics if m.get(key) is not None]
                train_metrics[key] = sum(values) / len(values) if values else None
            grad_norm = sum(grad_norms) / len(grad_norms) if grad_norms else None
            trained = time.perf_counter()

            student.eval()
            val_metrics = {}
            if validation is not None and (step % val_interval == 0 or step == steps):
                val_metrics = _gkd_validate(
                    teacher, student, validation, logit_chunk_size, world_size, device,
                )
            val_kl = val_metrics.get(selection_metric, math.inf)
            improved = val_kl < best_kl
            outputs = [output / "best"] if improved else []
            if step % save_interval == 0 or step == steps:
                outputs.append(output / f"step_{step}")
            final = output / "final" if step == steps else None

            recalls = {}
            if outputs or anchor is not None:
                save = partial(
                    _gkd_save, teacher, student, tokenizer, student_path, outputs, final=final,
                )
                recalls, accepted = _on_primary(
                    save, rank=rank, distributed=world_size > 1, device=device,
                )
                if outputs:
                    metrics["gkd/checkpoint_accepted"] = accepted
                if improved and accepted:
                    best_kl = val_kl

            record = {
                "step": step, **train_metrics, **val_metrics, **metrics,
                **{f"gkd/bank_0_recall_1024_layer_{i}": value for i, value in recalls.items()},
                "policy/grad_norm": grad_norm,
                "timing/generate": generated - start, "timing/train": trained - generated,
                "timing/step": time.perf_counter() - start,
            }
            if rank == 0:
                print(f"GKD_STEP {json.dumps(record)}", flush=True)
            history.append(record)
        return history
    finally:
        if initialize_dist:
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="Train a converted checkpoint with upstream SkyRL FSDP")
    train.add_argument("--student", required=True)
    train.add_argument("--teacher", required=True)
    train.add_argument("--train-data", nargs="+", required=True)
    train.add_argument("--val-data", nargs="*", default=[])
    train.add_argument("--gpus", type=int, default=1)
    train.add_argument("--train-scope", choices=("all", "rwkv"), default="all")
    train.add_argument("overrides", nargs="*", metavar="key=value")

    gkd = sub.add_parser("gkd", help="Distill with full-vocabulary forward KL on student rollouts")
    gkd.add_argument("--student", dest="student_path", required=True)
    gkd.add_argument("--teacher", dest="teacher_path", required=True)
    gkd.add_argument("--train-data", type=Path, required=True)
    gkd.add_argument("--val-bin", type=Path)
    gkd.add_argument(
        "--val-interval", type=int, default=1,
        help="Validate every N steps and on the final step when --val-bin is provided",
    )
    gkd.add_argument("--anchor-bin", type=Path)
    gkd.add_argument("--anchor-seqs-per-gpu", type=int, default=16)
    gkd.add_argument("--anchor-seq-len", type=int, default=4096)
    gkd.add_argument("--anchor-weight", type=float, default=0.5)
    gkd.add_argument("--output", type=Path, required=True)
    gkd.add_argument("--steps", type=int, default=16)
    gkd.add_argument("--batch-per-gpu", type=int, default=32)
    gkd.add_argument(
        "--mini-batch-per-gpu", type=int,
        help="Split each rollout batch into sequential optimizer updates of this size",
    )
    gkd.add_argument("--max-input-length", type=int, default=2048)
    gkd.add_argument("--max-generate-length", type=int, default=16384)
    gkd.add_argument("--temperature", type=float, default=1.0)
    gkd.add_argument("--top-p", type=float, default=1.0)
    gkd.add_argument("--top-k", type=int, default=-1)
    gkd.add_argument("--min-p", type=float, default=0.0)
    gkd.add_argument("--repetition-penalty", type=float, default=1.0)
    gkd.add_argument("--lr", type=float, default=5e-5)
    gkd.add_argument(
        "--projection-lr-scale", type=float, default=1.0,
        help="Scale LR on native local-attention frontend weights (0.0 locks local W window)",
    )
    gkd.add_argument(
        "--decay-lr-scale", type=float, default=1.0,
        help="Scale LR on RWKV decay and erasure controls (w/a/k_k/k_a)",
    )
    gkd.add_argument(
        "--gdn-lr-scale", type=float, default=1.0,
        help="Scale LR on retained GDN layer weights when training tmix/all",
    )
    gkd.add_argument(
        "--hidden-weight", type=float, default=0.0,
        help="Auxiliary final hidden-state normalized MSE weight alongside logit KL",
    )
    gkd.add_argument(
        "--layer-hidden-weight", type=float, default=0.0,
        help="Mean decoder-layer normalized MSE weight on supervised tokens",
    )
    gkd.add_argument(
        "--reverse-kl-weight", type=float, default=0.0,
        help="Mix weight in [0, 1] for on-policy Reverse KL (0=Forward KL, 1=Reverse KL)",
    )
    gkd.add_argument(
        "--trim-loops", action=argparse.BooleanOptionalAction, default=False,
        help="Trim student rollouts right before the first repeated 32-token block",
    )
    gkd.add_argument("--warmup-steps", type=int, default=2)
    gkd.add_argument("--logit-chunk-size", type=int, default=1024)
    gkd.add_argument("--train-scope", choices=("rwkv", "tmix", "all"), default="rwkv")
    gkd.add_argument(
        "--freeze-norms", action=argparse.BooleanOptionalAction, default=False,
        help="Freeze decoder norms when training only RWKV layers (--train-scope rwkv)",
    )
    gkd.add_argument("--save-interval", type=int, default=4)
    gkd.add_argument("--seed", type=int, default=42)
    gkd.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=True)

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
    elif args.command == "gkd":
        options = vars(args)
        del options["command"]
        run_on_policy_gkd(**options)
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
        run_experiment = importlib.import_module("examples.qwen3_5.opd")._run_experiment
        cfg = build_opd_config(
            args.student,
            args.teacher,
            args.train_data,
            val_data=args.val_data,
            gpus=args.gpus,
            overrides=args.overrides,
        )
        validate_cfg(cfg)
        os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")
        # Ray reads this setting when it is imported, before main() runs.
        ray_constants.RAY_ENABLE_UV_RUN_RUNTIME_ENV = ray_constants.env_bool(
            "RAY_ENABLE_UV_RUN_RUNTIME_ENV", True
        )
        initialize_ray(cfg)
        try:
            ray.get(ray.remote(num_cpus=1)(run_experiment).remote(cfg, args.train_scope))
        finally:
            ray.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
