"""Standard lm-eval and compression-based language model evaluation."""

import gc
import json
import math
import random
from collections import defaultdict
from collections.abc import Mapping
from functools import partial
from numbers import Real
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_UNCHEATABLE_PATH = Path.home() / "Projects/MachineLearning/uncheatable-eval"
MULTIPLE_CHOICE_SUITES = frozenset({"MMLU", "MMLU-Pro", "C-Eval"})
NON_THINKING_CHAT_SUITES = frozenset({"HumanEval", "MBPP"})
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
    "GSM8K": ("gsm8k_cot_zeroshot", "exact_match", "flexible-extract"),
    "HumanEval": ("humaneval_instruct", "pass@1", "create_test"),
    "MBPP": ("mbpp_instruct", "pass_at_1", "extract_code"),
}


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


def _evaluate_distributed(wrapper, evaluate):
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
        local = methods[method](requests) if requests else []
        results = [None] * size if rank == 0 else None
        dist.gather_object(local, results, dst=0)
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
        work.append({"method": method, "requests_per_rank": [len(part) for part in parts]})
        _, results = exchange([(method, part) for part in parts])
        responses = [None] * len(requests)
        for indices, values in zip(positions, results, strict=True):
            for index, value in zip(indices, values, strict=True):
                responses[index] = value
        return responses

    if rank != 0:
        while exchange()[0]:
            pass
        return None
    try:
        result = evaluate(dispatch)
        result["workers"] = work
        return result
    finally:
        dist.scatter_object_list([None], [None] * size, src=0)


def _distributed_lm(wrapper, dispatch):
    from lm_eval.api.model import LM

    class DistributedLM(LM):
        # lm-eval aggregates on rank zero while each worker uses its own HFLM.
        loglikelihood = staticmethod(partial(dispatch, "loglikelihood"))
        loglikelihood_rolling = staticmethod(partial(dispatch, "loglikelihood_rolling"))
        generate_until = staticmethod(partial(dispatch, "generate_until"))
        apply_chat_template = staticmethod(wrapper.apply_chat_template)
        chat_template = staticmethod(wrapper.chat_template)

        @property
        def tokenizer_name(self):
            return wrapper.tokenizer_name

        def __getattr__(self, name):
            return getattr(wrapper, name)

    return DistributedLM()


def run_lm_eval(
    model,
    tokenizer=None,
    tasks=(),
    *,
    batch_size=1,
    gen_batch_size=None,
    num_fewshot=None,
    limit=None,
    device=None,
    max_length=None,
    max_gen_toks=None,
    apply_chat_template=False,
    fewshot_as_multiturn=False,
    enable_thinking=False,
    think_end_token=None,
    gen_kwargs=None,
    prefill=None,
    benchmarks=(),
    samples_per_suite=500,
    sample_seed=42,
    **kwargs,
):
    """Evaluate a checkpoint or live transformers model with EleutherAI HFLM."""
    if benchmarks and (tasks or limit is not None):
        raise ValueError("Benchmark suites require no explicit tasks or task limit")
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
    if max_gen_toks is not None:
        if isinstance(gen_kwargs, str):
            from lm_eval.utils import simple_parse_args_string

            gen_kwargs = simple_parse_args_string(gen_kwargs)
        gen_kwargs = dict(gen_kwargs or {}, max_gen_toks=max_gen_toks)
    if apply_chat_template and enable_thinking and think_end_token is None:
        think_end_token = "</think>"
    model_options = {
        key: value for key, value in {"device": device, "max_length": max_length}.items()
        if value is not None
    }

    def evaluate_group(suites, *, chat, thinking):
        options = model_options.copy()
        if chat:
            options.update(
                enable_thinking=thinking,
                think_end_token=think_end_token if thinking else None,
            )
        group_batch_size = gen_batch_size if (chat and gen_batch_size is not None) else batch_size
        wrapper = HFLM(
            pretrained=model, tokenizer=tokenizer, backend="causal", batch_size=group_batch_size,
            **options,
        )
        if prefill is not None:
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

        eval_options = dict(
            kwargs,
            num_fewshot=0 if (chat and num_fewshot is None) else num_fewshot,
            apply_chat_template=chat,
            fewshot_as_multiturn=chat and fewshot_as_multiturn,
        )
        if gen_kwargs is not None and (
            not apply_chat_template or (chat and thinking == enable_thinking)
        ):
            eval_options["gen_kwargs"] = gen_kwargs
        elif chat and enable_thinking and not thinking:
            # Instruct code tasks prefill gen_prefix (```python), so run them non-thinking.
            eval_options["gen_kwargs"] = {
                "max_gen_toks": min(max_gen_toks, 2048) if max_gen_toks is not None else 2048,
            }

        def evaluate(lm):
            if not suites:
                return simple_evaluate(model=lm, tasks=list(tasks), limit=limit, **eval_options)
            from lm_eval.tasks import TaskManager

            manager = eval_options.pop("task_manager", None) or TaskManager()
            definitions = CHAT_BENCHMARKS if chat else STANDARD_BENCHMARKS
            plans, selected_tasks = {}, {}
            for suite in suites:
                suite_tasks = manager.load([definitions[suite][0]])["tasks"]
                plan = _suite_samples(suite_tasks, samples_per_suite, sample_seed)
                plans[suite] = plan
                selected_tasks.update({name: suite_tasks[name] for name in plan})
            eval_options.update(task_manager=manager, log_samples=True, bootstrap_iters=0)
            samples = {name: indices for plan in plans.values() for name, indices in plan.items()}
            result = simple_evaluate(
                model=lm,
                tasks=list(selected_tasks.values()),
                samples=samples,
                **eval_options,
            )
            result["benchmarks"] = _benchmark_scores(result, plans, definitions)
            return result

        if dist.is_initialized() and dist.get_world_size() > 1:
            return _evaluate_distributed(
                wrapper, lambda dispatch: evaluate(_distributed_lm(wrapper, dispatch)),
            )
        return evaluate(wrapper)

    if not apply_chat_template or not benchmarks:
        return evaluate_group(benchmarks, chat=apply_chat_template, thinking=enable_thinking)

    mc_suites = [suite for suite in benchmarks if suite in MULTIPLE_CHOICE_SUITES]
    non_thinking_gen = [
        suite for suite in benchmarks
        if suite not in MULTIPLE_CHOICE_SUITES
        and (not enable_thinking or suite in NON_THINKING_CHAT_SUITES)
    ]
    thinking_gen = [
        suite for suite in benchmarks
        if suite not in MULTIPLE_CHOICE_SUITES
        and enable_thinking and suite not in NON_THINKING_CHAT_SUITES
    ]
    result = None
    for suites, chat, thinking in (
        (mc_suites, False, False),
        (non_thinking_gen, True, False),
        (thinking_gen, True, True),
    ):
        if not suites:
            continue
        part = evaluate_group(suites, chat=chat, thinking=thinking)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if result is None:
            result = part
        elif part is not None:
            for key in ("results", "samples", "benchmarks"):
                result[key].update(part[key])
            if "workers" in part:
                result["workers"].extend(part["workers"])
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
        telemetry = {"workers", "wall_seconds", "batch_size", "gen_batch_size"}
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
