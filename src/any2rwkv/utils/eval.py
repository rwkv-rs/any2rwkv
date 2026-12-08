"""Standard lm-eval and compression-based language model evaluation."""

import json
import math
import random
import re
from collections import defaultdict
from collections.abc import Mapping
from functools import partial
from numbers import Real
from pathlib import Path
from statistics import fmean
from time import perf_counter
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_UNCHEATABLE_PATH = Path.home() / "Projects/MachineLearning/uncheatable-eval"
THINKING_CONTEXT_LENGTH = 8192
THINKING_MAX_GEN_TOKS = 4096
STANDARD_BENCHMARKS = {
    "MMLU": ("mmlu", "acc", "none"),
    "MMLU-Pro": ("leaderboard_mmlu_pro", "acc", "none"),
    "C-Eval": ("ceval-valid", "acc", "none"),
    "GSM8K": ("gsm8k_cot", "exact_match", "flexible-extract"),
    "MATH-500": ("minerva_math500", "math_verify", "none"),
    "HumanEval": ("humaneval", "pass@1", "create_test"),
    "MBPP": ("mbpp", "pass_at_1", "none"),
}
CHAT_BENCHMARKS = STANDARD_BENCHMARKS | {
    "MMLU-Pro": ("mmlu_pro", "exact_match", "custom-extract"),
    "HumanEval": ("humaneval_instruct", "pass@1", "create_test"),
    "MBPP": ("mbpp_instruct", "pass_at_1", "extract_code"),
}
THINKING_BENCHMARKS = CHAT_BENCHMARKS | {
    "GSM8K": ("gsm8k_cot_zeroshot", "exact_match", "flexible-extract"),
}


def _compact_cache(cache, indices):
    """Drop finished batch rows from either HF DynamicCache (with GDN) or Qwen35RWKVCache."""
    if hasattr(cache, "frontend_states"):
        cache.batch_select_indices(indices)
        return
    for layer in cache.layers:
        if hasattr(layer, "batch_select_indices"):
            layer.batch_select_indices(indices)
            continue
        for attr in ("conv_states", "recurrent_states"):
            val = getattr(layer, attr, None)
            if isinstance(val, list):
                setattr(
                    layer,
                    attr,
                    [
                        t.index_select(0, indices.to(t.device)) if t is not None else None
                        for t in val
                    ],
                )
            elif isinstance(val, dict):
                setattr(
                    layer,
                    attr,
                    {
                        k: (t.index_select(0, indices.to(t.device)) if t is not None else None)
                        for k, t in val.items()
                    },
                )
            elif isinstance(val, torch.Tensor):
                setattr(layer, attr, val.index_select(0, indices.to(val.device)))


def _sample_next_token(
    logits,
    *,
    seen,
    do_sample,
    temperature,
    top_k,
    top_p,
    presence_penalty,
    repetition_penalty,
    generator,
):
    scores = logits.float()
    if seen is not None:
        if presence_penalty:
            scores = scores.where(~seen, scores - presence_penalty)
        if repetition_penalty != 1.0:
            penalized = torch.where(
                scores < 0, scores * repetition_penalty, scores / repetition_penalty,
            )
            scores = scores.where(~seen, penalized)
    if not do_sample:
        return scores.argmax(dim=-1, keepdim=True)
    if temperature != 1.0:
        scores = scores / temperature
    if 0 < top_k < scores.shape[-1]:
        top_scores, top_indices = torch.topk(scores, top_k, dim=-1)
        probs = F.softmax(top_scores, dim=-1)
        if top_p < 1.0:
            cumprobs = probs.cumsum(dim=-1)
            remove = (cumprobs - probs) > top_p
            remove[:, 0] = False
            probs = probs.masked_fill(remove, 0.0)
            probs = probs / probs.sum(dim=-1, keepdim=True)
        picked = torch.multinomial(probs, num_samples=1, generator=generator)
        return top_indices.gather(-1, picked)
    probs = F.softmax(scores, dim=-1)
    if top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
        cumprobs = sorted_probs.cumsum(dim=-1)
        remove = (cumprobs - sorted_probs) > top_p
        remove[:, 0] = False
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
        picked = torch.multinomial(sorted_probs, num_samples=1, generator=generator)
        return sorted_indices.gather(-1, picked)
    return torch.multinomial(probs, num_samples=1, generator=generator)


@torch.no_grad()
def fast_thinking_generate(
    model,
    context,
    *,
    max_length,
    eos_token_id,
    attention_mask=None,
    pad_token_id=None,
    do_sample=False,
    temperature=1.0,
    top_k=0,
    top_p=1.0,
    presence_penalty=0.0,
    repetition_penalty=1.0,
    prefill=None,
    generator=None,
    compact_interval=32,
):
    """Batched Thinking decode with O(1) presence penalty, top-k-first sampling and row pruning."""
    batch, width = context.shape
    max_new = max_length - width
    if max_new <= 0:
        return context
    device = context.device
    eos_list = eos_token_id if isinstance(eos_token_id, (list, tuple)) else [eos_token_id]
    eos_tensor = torch.tensor(eos_list, device=device, dtype=context.dtype)
    pad_id = pad_token_id if pad_token_id is not None else eos_list[0]
    is_rwkv = getattr(model.config, "model_type", None) == "qwen3_5_rwkv"

    cache = None
    if prefill is not None and attention_mask is not None:
        cache = prefill(context, attention_mask)
    if cache is not None:
        out = model(
            input_ids=context[:, -1:].contiguous(), cache=cache, use_cache=True, logits_to_keep=1,
        )
        use_mask = False
        full_mask = None
        cur_pos = None
    elif is_rwkv:
        if attention_mask is not None and not bool(attention_mask.all()):
            out = model(
                input_ids=context, attention_mask=attention_mask, use_cache=True, logits_to_keep=1,
            )
        else:
            out = model(input_ids=context, use_cache=True, logits_to_keep=1)
        use_mask = False
        full_mask = None
        cur_pos = None
    else:
        if attention_mask is None:
            attention_mask = torch.ones_like(context, dtype=torch.long)
        position_ids = attention_mask.long().cumsum(-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 0)
        out = model(
            input_ids=context,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=True,
            logits_to_keep=1,
        )
        use_mask = True
        full_mask = torch.ones((batch, width + max_new), dtype=attention_mask.dtype, device=device)
        full_mask[:, :width] = attention_mask
        cur_pos = position_ids[:, -1:] + 1

    cache = getattr(out, "cache", None)
    if cache is None:
        cache = out.past_key_values
    logits = out.logits[:, -1, :]
    vocab = logits.shape[-1]
    seen = (
        torch.zeros((batch, vocab), device=device, dtype=torch.bool)
        if (presence_penalty or repetition_penalty != 1.0)
        else None
    )
    generated = torch.full((batch, max_new), pad_id, device=device, dtype=context.dtype)
    active_rows = torch.arange(batch, device=device)
    done = torch.zeros(batch, device=device, dtype=torch.bool)
    actual_steps = max_new

    for step in range(max_new):
        next_token = _sample_next_token(
            logits,
            seen=seen,
            do_sample=do_sample,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            presence_penalty=presence_penalty,
            repetition_penalty=repetition_penalty,
            generator=generator,
        )
        next_flat = next_token.squeeze(1)
        write_token = torch.where(done, pad_id, next_flat)
        generated[active_rows, step] = write_token
        if seen is not None:
            seen.scatter_(1, next_token, True)
        done = done | torch.isin(next_flat, eos_tensor)

        if (step + 1) % compact_interval == 0 or step + 1 == max_new:
            keep = torch.nonzero(~done, as_tuple=False).squeeze(1)
            if keep.numel() == 0:
                actual_steps = step + 1
                break
            if step + 1 < max_new and keep.numel() < active_rows.numel():
                _compact_cache(cache, keep)
                next_token = next_token.index_select(0, keep)
                active_rows = active_rows.index_select(0, keep)
                done = done.index_select(0, keep)
                if seen is not None:
                    seen = seen.index_select(0, keep)
                if use_mask:
                    full_mask = full_mask.index_select(0, keep)
                    cur_pos = cur_pos.index_select(0, keep)

        if step + 1 < max_new:
            if use_mask:
                out = model(
                    input_ids=next_token,
                    attention_mask=full_mask[:, :width + step + 1],
                    position_ids=cur_pos,
                    cache=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                cur_pos = cur_pos + 1
            else:
                out = model(
                    input_ids=next_token,
                    cache=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
            cache = getattr(out, "cache", None)
            if cache is None:
                cache = out.past_key_values
            logits = out.logits[:, -1, :]

    return torch.cat((context, generated[:, :actual_steps]), dim=1)


def _thinking_code_predictions(responses, docs):
    predictions = []
    for candidates in responses:
        code = []
        for response in candidates:
            block = re.search(
                r"```(?:python)?[ \t]*\r?\n(.*?)(?:```|\Z)", response, re.DOTALL | re.I,
            )
            code.append(block[1] if block else response)
        predictions.append(code)
    return predictions


def _build_likelihood_requests(build, wrapper, **options):
    template_args = wrapper.chat_template_args
    wrapper.chat_template_args = dict(template_args, enable_thinking=False)
    try:
        return build(**options)
    finally:
        wrapper.chat_template_args = template_args


def _build_mmlu_requests(build, **options):
    options.update(
        apply_chat_template=False, fewshot_as_multiturn=False,
        chat_template=None, tokenizer_name="", system_instruction=None,
    )
    return build(**options)


def _thinking_task_manager(manager, wrapper, *, qwen_sampling=False):
    class ThinkingTaskManager(manager):
        def load(self, task_list):
            loaded = super().load(task_list)
            for name, task in loaded["tasks"].items():
                if task.OUTPUT_TYPE != "generate_until":
                    if name.startswith("mmlu_"):
                        if qwen_sampling and task.get_config("num_fewshot") is None:
                            task.set_config("num_fewshot", 5)
                        task.build_all_requests = partial(
                            _build_mmlu_requests, task.build_all_requests,
                        )
                    else:
                        task.build_all_requests = partial(
                            _build_likelihood_requests, task.build_all_requests, wrapper,
                        )
                    continue
                code_task = name in {"humaneval_instruct", "mbpp_instruct"}
                if qwen_sampling:
                    task.set_config("generation_kwargs", {
                        "do_sample": True,
                        "temperature": 0.6 if code_task else 1.0,
                        "top_p": 0.95,
                        "top_k": 20,
                        "presence_penalty": 0.0 if code_task else 1.5,
                        "repetition_penalty": 1.0,
                    }, update=True)
                if code_task:
                    from lm_eval.filters import build_filter_ensemble

                    task.set_config("gen_prefix", None)
                    task.set_config(
                        "doc_to_text",
                        task.get_config("doc_to_text")
                        + "\nReturn the complete Python solution in a fenced Python code block.",
                    )
                    task._filters = [build_filter_ensemble(
                        "create_test" if name == "humaneval_instruct" else "extract_code",
                        [("custom", {"filter_fn": _thinking_code_predictions})],
                    )]
                elif name == "minerva_math500":
                    task.set_config(
                        "doc_to_text",
                        "{{ problem }}\nPut your final answer in \\boxed{...}.",
                    )
                elif name == "gsm8k_cot_zeroshot":
                    task.set_config(
                        "doc_to_text",
                        '{{ question }}\nEnd your response with "The answer is <number>."',
                    )
            return loaded

    return ThinkingTaskManager()


def _suite_samples(tasks, size, seed):
    if size is None or size == 0:
        return {name: list(range(len(task.eval_docs))) for name, task in sorted(tasks.items())}
    if size < 0:
        raise ValueError("Benchmark sample size must be nonnegative")
    population = [
        (name, index)
        for name, task in sorted(tasks.items())
        for index in range(len(task.eval_docs))
    ]
    samples = defaultdict(list)
    for name, index in random.Random(seed).sample(population, min(size, len(population))):
        samples[name].append(index)
    # lm-eval walks the source dataset in ascending document order.
    return {name: sorted(indices) for name, indices in sorted(samples.items())}


def _benchmark_scores(results, plans, benchmarks=STANDARD_BENCHMARKS):
    scores = {}
    for suite, plan in plans.items():
        _, metric, filter_name = benchmarks[suite]
        values, documents = [], {}
        for name, indices in plan.items():
            selected = [
                entry for entry in results["samples"][name] if entry["filter"] == filter_name
            ]
            recorded = {entry["doc_id"]: entry["doc_hash"] for entry in selected}
            if sorted(recorded) != indices or len(selected) != len(indices):
                raise ValueError(f"{name} evaluated a different sample than requested")
            documents[name] = {str(index): document for index, document in recorded.items()}
            values.extend(entry[metric] for entry in selected)
        scores[suite] = {"score": fmean(values), "count": len(values), "documents": documents}
    return scores


def _evaluate_distributed(wrapper, evaluate, finish_generation=None, generation_batches=None):
    """Keep task aggregation on rank zero and shard inference across all replicas."""
    rank, size = dist.get_rank(), dist.get_world_size()
    names = ("loglikelihood", "loglikelihood_rolling", "generate_until")
    methods = {name: getattr(wrapper, name) for name in names}
    work = []

    def exchange(jobs=None):
        received = [None]
        dist.scatter_object_list(received, jobs, src=0)
        if received[0] is None:
            return False, None
        method, args = received[0]
        requests = [SimpleNamespace(args=item) for item in args]
        print(f"Rank {rank} started {method} ({len(requests)} requests)", flush=True)
        local = methods[method](requests) if requests else []
        print(f"Rank {rank} finished {method}", flush=True)
        trace = method == "generate_until" and generation_batches is not None
        payload = (local, list(generation_batches)) if trace else local
        if trace:
            generation_batches.clear()
        results = [None] * size if rank == 0 else None
        dist.gather_object(payload, results, dst=0)
        return True, results

    def dispatch(method, requests):
        parts = [[] for _ in range(size)]
        positions = [[] for _ in range(size)]
        likelihood_ranks = {}
        for index, request in enumerate(requests):
            if method == "loglikelihood":
                # Keep the answer choices for a prompt on one worker for HFLM's logits cache.
                worker = likelihood_ranks.setdefault(request.args[0], len(likelihood_ranks) % size)
            else:
                worker = index % size
            parts[worker].append(request.args)
            positions[worker].append(index)
        start = perf_counter()
        _, results = exchange([(method, part) for part in parts])
        stats = {
            "method": method,
            "requests_per_rank": [len(part) for part in parts],
            "seconds": perf_counter() - start,
        }
        work.append(stats)
        if method == "generate_until" and generation_batches is not None:
            results, batches = zip(*results, strict=True)
            stats["generation_batches"] = batches
        responses = [None] * len(requests)
        for indices, values in zip(positions, results, strict=True):
            for index, value in zip(indices, values, strict=True):
                responses[index] = value
        if method == "generate_until" and finish_generation is not None:
            return finish_generation(requests, responses)
        return responses

    if rank != 0:
        while exchange()[0]:
            pass
        return None
    for name in names:
        setattr(wrapper, name, partial(dispatch, name))
    try:
        result = evaluate()
        result["workers"] = work
        return result
    finally:
        dist.scatter_object_list([None], [None] * size, src=0)


@torch.no_grad()
def _loglikelihood_at_positions(wrapper, forward, requests, disable_tqdm=False, override_bs=None):
    """Batch causal requests while projecting only hidden states that score a continuation."""
    from tqdm import tqdm

    groups = defaultdict(list)
    for index, (_, context, continuation) in enumerate(requests):
        prefix = tuple((context + continuation[:-1])[-wrapper.max_length:])
        groups[prefix].append((index, continuation))
    prefixes = sorted(groups, key=lambda prefix: (-len(prefix), prefix))
    batch_size = override_bs or wrapper.batch_size
    device = wrapper.device
    res = [None] * len(requests)

    with tqdm(
        total=len(requests), disable=disable_tqdm, desc="Running loglikelihood requests",
    ) as progress:
        for start in range(0, len(prefixes), batch_size):
            chunk = prefixes[start:start + batch_size]
            width = len(chunk[0])
            input_ids = torch.tensor(
                [prefix + (0,) * (width - len(prefix)) for prefix in chunk], device=device,
            )
            rows, columns, choices = [], [], []
            for row, prefix in enumerate(chunk):
                longest = max(len(tokens) for _, tokens in groups[prefix])
                end = len(rows) + longest
                rows.extend([row] * longest)
                columns.extend(range(len(prefix) - longest, len(prefix)))
                choices.extend(
                    (index, tokens, end - len(tokens)) for index, tokens in groups[prefix]
                )

            logits = forward(
                input_ids, torch.tensor(rows, device=device), torch.tensor(columns, device=device),
            )
            log_probs = F.log_softmax(logits, dim=-1, dtype=wrapper.softmax_dtype)
            lengths = [len(tokens) for _, tokens, _ in choices]
            choice_width = max(lengths)
            positions = torch.tensor([
                list(range(offset, offset + len(tokens))) + [0] * (choice_width - len(tokens))
                for _, tokens, offset in choices
            ], device=device)
            targets = torch.tensor([
                tokens + [0] * (choice_width - len(tokens)) for _, tokens, _ in choices
            ], device=device)
            padding = (
                torch.arange(choice_width, device=device)
                >= torch.tensor(lengths, device=device)[:, None]
            )
            scores = log_probs[positions, targets].masked_fill(padding, 0).sum(dim=1)
            greedy = ((log_probs.argmax(dim=-1)[positions] == targets) | padding).all(dim=1)
            for (index, _, _), score, match in zip(
                choices, scores.tolist(), greedy.tolist(), strict=True,
            ):
                res[index] = (score, match)
                if requests[index][0] is not None:
                    wrapper.cache_hook.add_partial("loglikelihood", requests[index][0], res[index])
            progress.update(len(choices))
    return res


def run_lm_eval(
    model,
    tokenizer=None,
    tasks=(),
    *,
    batch_size=1,
    num_fewshot=None,
    limit=None,
    device=None,
    max_length=None,
    max_gen_toks=None,
    apply_chat_template=False,
    fewshot_as_multiturn=False,
    enable_thinking=True,
    qwen_sampling=False,
    fast_generate=False,
    gen_kwargs=None,
    prefill=None,
    likelihood_forward=None,
    benchmarks=(),
    samples_per_suite=500,
    sample_seed=42,
    **kwargs,
):
    """Evaluate a checkpoint or live transformers model with EleutherAI HFLM."""
    thinking = apply_chat_template and enable_thinking
    if thinking:
        if max_length is None:
            max_length = THINKING_CONTEXT_LENGTH
        if max_gen_toks is None:
            max_gen_toks = THINKING_MAX_GEN_TOKS
    if samples_per_suite is not None and samples_per_suite < 0:
        raise ValueError("Benchmark sample size must be nonnegative")
    if max_gen_toks is not None:
        if max_gen_toks <= 0:
            raise ValueError("max_gen_toks must be positive")
        if max_length is not None and max_length <= max_gen_toks:
            raise ValueError("max_length must be greater than max_gen_toks")
    try:
        from lm_eval import simple_evaluate
        from lm_eval.models.huggingface import HFLM
    except ModuleNotFoundError as error:
        if error.name == "lm_eval":
            raise ImportError("Install the eval group with uv sync --group eval") from error
        raise
    if isinstance(model, Path):
        model = str(model)
    options = {
        key: value for key, value in {"device": device, "max_length": max_length}.items()
        if value is not None
    }
    if apply_chat_template:
        options["chat_template_args"] = {"enable_thinking": enable_thinking}
    if max_gen_toks is not None:
        if isinstance(gen_kwargs, str):
            from lm_eval.utils import simple_parse_args_string

            gen_kwargs = simple_parse_args_string(gen_kwargs)
        gen_kwargs = dict(gen_kwargs or {}, max_gen_toks=max_gen_toks)

        class BudgetedHFLM(HFLM):
            # HFLM exposes a read-only default and forwards unknown model kwargs.
            def __init__(self, *, max_gen_toks, **model_options):
                self._max_gen_toks = max_gen_toks
                super().__init__(**model_options)

            @property
            def max_gen_toks(self):
                return self._max_gen_toks

        HFLM = BudgetedHFLM
        options["max_gen_toks"] = max_gen_toks
    wrapper = HFLM(
        pretrained=model, tokenizer=tokenizer, backend="causal", batch_size=batch_size, **options
    )
    if gen_kwargs is not None:
        kwargs["gen_kwargs"] = gen_kwargs
    kwargs.update(
        apply_chat_template=apply_chat_template, fewshot_as_multiturn=fewshot_as_multiturn,
    )
    if likelihood_forward is not None:
        wrapper._loglikelihood_tokens = partial(
            _loglikelihood_at_positions, wrapper, likelihood_forward,
        )
    if prefill is not None and not (thinking and fast_generate):
        generate = wrapper._model_generate

        def generate_with_prefill(context, **options):
            cache = prefill(context, options["attention_mask"])
            if cache is None:
                return generate(context, **options)
            length = cache.get_seq_length()
            options["max_length"] -= length
            continuation = generate(context[:, length:].contiguous(), cache=cache, **options)
            return torch.cat((context[:, :length], continuation), dim=1)

        wrapper._model_generate = generate_with_prefill

    generation_batches = [] if thinking else None
    if thinking:
        from lm_eval.models.utils import normalize_gen_kwargs

        generate_until = wrapper.generate_until
        generate_tokens = wrapper._model_generate
        eos = wrapper.model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        eos_ids = sorted({token for token in [wrapper.eot_token_id, *eos] if token is not None})
        sampling_generator = None

        def generate_thinking_requests(requests, **options):
            nonlocal sampling_generator
            if qwen_sampling and (seed := kwargs.get("torch_random_seed", 1234)) is not None:
                rank_seed = seed + (dist.get_rank() if dist.is_initialized() else 0)
                torch.manual_seed(rank_seed)
                if fast_generate and isinstance(wrapper.model, torch.nn.Module):
                    sampling_generator = torch.Generator(device=wrapper.model.device)
                    sampling_generator.manual_seed(rank_seed)
            requests = [
                SimpleNamespace(args=(
                    prompt, normalize_gen_kwargs(dict(settings, until=[]), wrapper.max_gen_toks),
                ))
                for prompt, settings in (request.args for request in requests)
            ]
            return generate_until(requests, **options)

        def generate_thinking_tokens(context, *, stop, max_length, **options):
            start = perf_counter()
            batch, width = context.shape
            if fast_generate and isinstance(wrapper.model, torch.nn.Module):
                tokens = fast_thinking_generate(
                    wrapper.model,
                    context,
                    max_length=max_length,
                    eos_token_id=eos_ids,
                    attention_mask=options.get("attention_mask"),
                    pad_token_id=options.get("pad_token_id", wrapper.tokenizer.pad_token_id),
                    do_sample=bool(options.get("do_sample", False)),
                    temperature=float(options.get("temperature", 1.0)),
                    top_k=int(options.get("top_k", 0) or 0),
                    top_p=float(options.get("top_p", 1.0)),
                    presence_penalty=float(options.get("presence_penalty", 0.0) or 0.0),
                    repetition_penalty=float(options.get("repetition_penalty", 1.0) or 1.0),
                    prefill=prefill,
                    generator=sampling_generator,
                )
            else:
                options.pop("presence_penalty", None)
                tokens = generate_tokens(
                    context, max_length=max_length, stop=[], **dict(options, eos_token_id=eos_ids),
                )
            completion = tokens[:, width:]
            steps = completion.shape[1]
            ended = torch.isin(completion, completion.new_tensor(eos_ids))
            finished = ended.any(dim=1)
            lengths = torch.where(finished, ended.int().argmax(dim=1) + 1, steps)
            generation_batches.append({
                "batch_size": batch,
                "prompt_width": width,
                "steps": steps,
                "tokens": lengths.sum().item(),
                "hit_cap": (~finished).sum().item() if tokens.shape[1] == max_length else 0,
                "seconds": perf_counter() - start,
            })
            return tokens

        wrapper.generate_until = generate_thinking_requests
        wrapper._model_generate = generate_thinking_tokens

    if likelihood_forward is not None and dist.is_initialized():
        generate_batch = wrapper._model_generate
        rank = dist.get_rank()

        def trace_generation(context, **options):
            batch, prompt_width = context.shape
            budget = options["max_length"] - prompt_width
            start = perf_counter()
            print(f"Rank {rank} generation batch {batch} prompts", flush=True)
            tokens = generate_batch(context, **options)
            print(
                f"Rank {rank} generated {tokens.shape[1] - prompt_width}/{budget} steps "
                f"for {batch} prompts in {perf_counter() - start:.3f}s", flush=True,
            )
            return tokens

        wrapper._model_generate = trace_generation

    thinking_counts = defaultdict(lambda: {"count": 0, "closed": 0, "nonempty_final": 0})

    def finish_generation(requests, responses):
        finals = []
        for request, response in zip(requests, responses, strict=True):
            _, delimiter, answer = response.partition("</think>")
            final = answer.lstrip()
            counts = thinking_counts[request.task_name]
            counts["count"] += 1
            counts["closed"] += bool(delimiter)
            counts["nonempty_final"] += bool(final)
            finals.append(final)
        return finals

    def evaluate():
        if not benchmarks:
            if thinking:
                from lm_eval.tasks import TaskManager

                kwargs["task_manager"] = _thinking_task_manager(
                    TaskManager, wrapper, qwen_sampling=qwen_sampling,
                )
            return simple_evaluate(
                model=wrapper, tasks=list(tasks), num_fewshot=num_fewshot, limit=limit, **kwargs
            )
        from lm_eval.tasks import TaskManager

        if tasks or limit is not None:
            raise ValueError("Benchmark suites require no explicit tasks or task limit")
        manager = TaskManager()
        definitions = (
            THINKING_BENCHMARKS if thinking
            else CHAT_BENCHMARKS if apply_chat_template else STANDARD_BENCHMARKS
        )
        plans, selected_tasks = {}, {}
        for suite in benchmarks:
            name = definitions[suite][0]
            suite_tasks = manager.load([name])["tasks"]
            if name == "humaneval_instruct" and not thinking:
                # Its assistant prefix and code filter handle Markdown, but the
                # inherited completion stops can cut off valid Python code.
                suite_tasks[name].set_config("generation_kwargs", {"until": []}, update=True)
            plan = _suite_samples(suite_tasks, samples_per_suite, sample_seed)
            plans[suite] = plan
            selected_tasks.update({name: suite_tasks[name] for name in plan})
        result = simple_evaluate(
            model=wrapper,
            tasks=list(selected_tasks.values()),
            task_manager=(
                _thinking_task_manager(TaskManager, wrapper, qwen_sampling=qwen_sampling)
                if thinking else manager
            ),
            num_fewshot=num_fewshot,
            samples={name: indices for plan in plans.values() for name, indices in plan.items()},
            log_samples=True,
            bootstrap_iters=0,
            **kwargs,
        )
        result["benchmarks"] = _benchmark_scores(result, plans, definitions)
        if thinking:
            for suite, plan in plans.items():
                counts = [thinking_counts[name] for name in plan if name in thinking_counts]
                if counts:
                    result["benchmarks"][suite]["thinking"] = {
                        key: sum(count[key] for count in counts) for key in counts[0]
                    }
        return result

    if dist.is_initialized() and dist.get_world_size() > 1:
        return _evaluate_distributed(
            wrapper, evaluate, finish_generation if thinking else None, generation_batches,
        )
    if thinking:
        generate_requests = wrapper.generate_until

        def generate_final_answers(requests, **options):
            return finish_generation(requests, generate_requests(requests, **options))

        wrapper.generate_until = generate_final_answers
    result = evaluate()
    if thinking:
        result["generation_batches"] = generation_batches
    return result


def _rows(paths):
    for path in paths:
        path = Path(path).expanduser()
        if path.is_dir():
            jsonl = sorted(path.rglob("*.jsonl"))
            if not jsonl:
                raise FileNotFoundError(f"No JSONL datasets under {path}")
            yield from _rows(jsonl)
            continue
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    if "content" in row:
                        content = row["content"]
                    else:
                        content = row["text"]
                    yield row.get("category") or row.get("domain") or path.stem, content


def _nll(model, ids, context_length, stride, device):
    total = 0.0
    count = 0
    for start in range(1, len(ids), stride):
        end = min(start + stride, len(ids))
        begin = max(0, end - context_length - 1)
        inputs = torch.tensor([ids[begin : end - 1]], device=device)
        logits = model(input_ids=inputs, use_cache=False).logits[0, -(end - start) :]
        target = torch.tensor(ids[start:end], device=device)
        total += F.cross_entropy(logits.float(), target, reduction="sum").item()
        count += end - start
    return total, count


@torch.inference_mode()
def run_uncheatable_eval(
    model,
    tokenizer=None,
    dataset_paths=None,
    *,
    context_length=2048,
    stride=None,
    limit=None,
    device=None,
):
    """Score JSONL content by domain with a sliding-window PyTorch NLL evaluator."""
    if isinstance(model, (str, Path)):
        tokenizer = tokenizer or AutoTokenizer.from_pretrained(model)
        model = AutoModelForCausalLM.from_pretrained(model, dtype="auto")
        if device is not None:
            model.to(device)
    if tokenizer is None:
        raise ValueError("A tokenizer is required when scoring a live model")
    model.eval()
    device = model.device if device is None else torch.device(device)
    stride = max(1, context_length // 2) if stride is None else stride
    if not 1 <= stride <= context_length:
        raise ValueError("stride must be between 1 and context_length")
    paths = DEFAULT_UNCHEATABLE_PATH if dataset_paths is None else dataset_paths
    if isinstance(paths, (str, Path)):
        paths = [paths]
    total = defaultdict(lambda: {"nll": 0.0, "tokens": 0, "bytes": 0, "documents": 0})
    prefix = tokenizer.bos_token_id
    if prefix is None:
        prefix = tokenizer.eos_token_id
    if prefix is None:
        raise ValueError("Compression scoring requires a BOS or EOS token for the first prediction")
    for domain, text in _rows(paths):
        if not text:
            continue
        domain_total = total[domain]
        if limit is not None and domain_total["documents"] >= limit:
            continue
        ids = [prefix, *tokenizer.encode(text, add_special_tokens=False)]
        nll, tokens = _nll(model, ids, context_length, stride, device)
        domain_total["nll"] += nll
        domain_total["tokens"] += tokens
        domain_total["bytes"] += len(text.encode("utf-8"))
        domain_total["documents"] += 1
    for data in total.values():
        data["bits_per_byte"] = data["nll"] / (math.log(2) * data["bytes"])
        data["compression_rate"] = data["bits_per_byte"] * 100 / 8
    return dict(total)


def _numbers(report, prefix=""):
    for key, value in report.items():
        path = f"{prefix}/{key}" if prefix else key
        if isinstance(value, Mapping):
            yield from _numbers(value, path)
        elif isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value):
            yield path, value


def compare_benchmarks(source, converted):
    if source.keys() != converted.keys():
        raise ValueError("Source and converted evaluations used different benchmarks")

    def compare(before, after, count):
        gap = abs(after - before)
        return {
            "count": count,
            "source": before,
            "converted": after,
            "absolute_gap": gap,
            "relative_gap": gap / before if before else (None if gap else 0.0),
        }

    rows = {}
    for suite, before in source.items():
        after = converted[suite]
        if before["documents"] != after["documents"] or before["count"] != after["count"]:
            raise ValueError(f"Source and converted evaluations used different {suite} questions")
        rows[suite] = compare(before["score"], after["score"], before["count"])
    average = compare(
        fmean(row["source"] for row in rows.values()),
        fmean(row["converted"] for row in rows.values()),
        sum(row["count"] for row in rows.values()),
    )
    rows["Macro average"] = average
    return rows


def compare_eval_reports(source_report, converted_report, output_dir=None):
    """Compare numeric metrics and optionally write JSON and Markdown reports."""
    metadata = {"benchmarks", "evaluation"}
    source = dict(_numbers({k: v for k, v in source_report.items() if k not in metadata}))
    converted = dict(_numbers({k: v for k, v in converted_report.items() if k not in metadata}))
    metrics = {
        name: {
            "source": source[name],
            "converted": converted[name],
            "delta": converted[name] - source[name],
        }
        for name in sorted(source.keys() & converted.keys())
    }
    lines = ["| Metric | Source | Converted | Delta |", "| --- | ---: | ---: | ---: |"]
    for name, row in metrics.items():
        label = name.replace("|", r"\|")
        lines.append(
            f"| {label} | {row['source']:.6g} | {row['converted']:.6g} | {row['delta']:+.6g} |"
        )
    result = {"metrics": metrics, "markdown": "\n".join(lines) + "\n"}
    if "benchmarks" in source_report:
        telemetry = {"workers", "wall_seconds", "generation_batches", "batch_size"}
        before_options = {
            k: v for k, v in source_report["evaluation"].items() if k not in telemetry
        }
        after_options = {
            k: v for k, v in converted_report["evaluation"].items() if k not in telemetry
        }
        if before_options != after_options:
            raise ValueError("Source and converted evaluations used different benchmark settings")
        rows = compare_benchmarks(source_report["benchmarks"], converted_report["benchmarks"])
        result["benchmarks"] = rows
        result["passed_relative_gap"] = all(
            row["relative_gap"] is not None and row["relative_gap"] < 0.05 for row in rows.values()
        )
        lines = [
            "| Benchmark | Questions | Source | Converted | Gap (pp) | Relative gap |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name, row in rows.items():
            relative = row["relative_gap"]
            relative = "n/a" if relative is None else f"{relative:.2%}"
            lines.append(
                f"| {name} | {row['count']} | {row['source']:.2%} | {row['converted']:.2%} | "
                f"{100 * row['absolute_gap']:.2f} | {relative} |"
            )
        result["markdown"] = "\n".join(lines) + "\n\n" + result["markdown"]
    if output_dir is not None:
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        (path / "eval_comparison.json").write_text(json.dumps(metrics, indent=2) + "\n")
        (path / "eval_comparison.md").write_text(result["markdown"])
        if "benchmarks" in result:
            payload = {key: result[key] for key in ("benchmarks", "passed_relative_gap")}
            (path / "benchmark_comparison.json").write_text(json.dumps(payload, indent=2) + "\n")
    return result
