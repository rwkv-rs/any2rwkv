"""Compare Qwen3.5 and a converted Qwen3.5-RWKV checkpoint."""

import argparse
import gc
import json
import os
from collections import defaultdict
from datetime import timedelta
from functools import partial
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
from transformers import AutoTokenizer

from any2rwkv.utils.eval import (
    CHAT_BENCHMARKS,
    DEFAULT_UNCHEATABLE_PATH,
    STANDARD_BENCHMARKS,
    compare_eval_reports,
    run_lm_eval,
    run_uncheatable_eval,
)

from .convert import load_source
from .modeling import Qwen35RWKVCache, Qwen35RWKVForCausalLM, apply_mixed_precision


@torch.no_grad()
def _flash_prefill(model, context, attention_mask):
    """Prefill unpadded prompts with FlashRWKV2 and batch their cached decode."""
    batch, width = context.shape
    offsets = (width - attention_mask.sum(dim=1)).tolist()
    if not any(offsets):
        return None
    buckets = defaultdict(list)
    for index, start in enumerate(offsets):
        if start < width - 1:
            buckets[start].append(index)
    cache = Qwen35RWKVCache(model.config)
    template = model.get_input_embeddings().weight.new_empty(batch, 1, model.config.hidden_size)
    for start, rows in buckets.items():
        for chunk_start in range(0, len(rows), 16):
            chunk = rows[chunk_start : chunk_start + 16]
            index = torch.tensor(chunk, device=context.device)
            tokens = context.index_select(0, index)[:, start:-1].contiguous()
            prefix = model.model(input_ids=tokens, use_cache=True).cache
            cache.copy_frontend_rows(prefix, index, batch)
            for layer in range(model.config.num_hidden_layers):
                if not model.config.is_rwkv_layer(layer):
                    conv = prefix.get_conv_state(layer)
                    recurrent = prefix.get_recurrent_state(layer)
                    if cache.get_conv_state(layer) is None:
                        cache.update_conv_state(conv.new_zeros(batch, *conv.shape[1:]), layer)
                        cache.update_recurrent_state(
                            recurrent.new_zeros(batch, *recurrent.shape[1:]), layer
                        )
                    cache.get_conv_state(layer).index_copy_(0, index, conv)
                    cache.get_recurrent_state(layer).index_copy_(0, index, recurrent)
                    continue
                shift, state, _ = cache.layer_states(layer, template, training=False)
                prefix_shift, prefix_state, _ = prefix.layer_states(
                    layer, template[: len(chunk)], training=False
                )
                shift.index_copy_(0, index, prefix_shift)
                state.index_copy_(0, index, prefix_state)
                cache.mark_layer_updated(layer)
    cache.advance(width - 1, batch, context.device)
    return cache


def _measure_model(
    model,
    tokenizer,
    *,
    tasks=(),
    dataset_paths=None,
    num_fewshot=None,
    limit=None,
    batch_size=1,
    gen_batch_size=None,
    context_length=None,
    stride=None,
    benchmarks=(),
    samples_per_suite=500,
    sample_seed=42,
    confirm_run_code=False,
    apply_chat_template=False,
    fewshot_as_multiturn=False,
    enable_thinking=False,
    think_end_token=None,
    max_gen_toks=None,
    gen_kwargs=None,
):
    if apply_chat_template and enable_thinking and think_end_token is None:
        think_end_token = "</think>"
    report = {}
    if tasks or benchmarks:
        prefill = None
        if isinstance(model, Qwen35RWKVForCausalLM) and model.device.type == "cuda":
            model.enable_decode_cuda_graph()
            prefill = partial(_flash_prefill, model)
        benchmark_options = {}
        if benchmarks:
            benchmark_options.update(
                benchmarks=benchmarks, samples_per_suite=samples_per_suite, sample_seed=sample_seed
            )
        if confirm_run_code:
            benchmark_options["confirm_run_unsafe_code"] = True
        start = perf_counter()
        results = run_lm_eval(
            model,
            tokenizer,
            tasks,
            batch_size=batch_size,
            gen_batch_size=gen_batch_size,
            num_fewshot=num_fewshot,
            limit=limit,
            max_length=context_length,
            max_gen_toks=max_gen_toks,
            apply_chat_template=apply_chat_template,
            fewshot_as_multiturn=fewshot_as_multiturn,
            enable_thinking=enable_thinking,
            think_end_token=think_end_token,
            gen_kwargs=gen_kwargs,
            prefill=prefill,
            **benchmark_options,
        )
        if results is None:
            return None
        report["lm_eval"] = results["results"]
        if benchmarks:
            report["benchmarks"] = results["benchmarks"]
            report["evaluation"] = {
                "sample_seed": sample_seed,
                "samples_per_suite": samples_per_suite,
                "context_length": context_length,
                "batch_size": batch_size,
                "gen_batch_size": gen_batch_size if gen_batch_size is not None else batch_size,
                "wall_seconds": perf_counter() - start,
                "num_fewshot_override": num_fewshot,
                "workers": results.get("workers", []),
            }
            if apply_chat_template:
                report["evaluation"].update(
                    apply_chat_template=True,
                    chat_num_fewshot=0 if num_fewshot is None else num_fewshot,
                    fewshot_as_multiturn=fewshot_as_multiturn,
                    enable_thinking=enable_thinking,
                    tasks={suite: CHAT_BENCHMARKS[suite][0] for suite in benchmarks},
                )
                if think_end_token is not None:
                    report["evaluation"]["think_end_token"] = think_end_token
            if max_gen_toks is not None:
                report["evaluation"]["max_gen_toks"] = max_gen_toks
            if gen_kwargs:
                report["evaluation"]["gen_kwargs"] = gen_kwargs
    if dataset_paths is not None:
        report["uncheatable_eval"] = run_uncheatable_eval(
            model,
            tokenizer,
            dataset_paths,
            context_length=2048 if context_length is None else context_length,
            stride=stride,
            limit=limit,
        )
    return report


def evaluate_qwen35(
    source,
    converted,
    *,
    source_tokenizer=None,
    converted_tokenizer=None,
    tasks=(),
    dataset_paths=None,
    output_dir=None,
    num_fewshot=None,
    limit=None,
    batch_size=1,
    gen_batch_size=None,
    context_length=None,
    stride=None,
    benchmarks=(),
    samples_per_suite=500,
    sample_seed=42,
    confirm_run_code=False,
    apply_chat_template=False,
    fewshot_as_multiturn=False,
    enable_thinking=False,
    think_end_token=None,
    max_gen_toks=None,
    gen_kwargs=None,
):
    options = dict(
        tasks=tasks,
        dataset_paths=dataset_paths,
        num_fewshot=num_fewshot,
        limit=limit,
        batch_size=batch_size,
        gen_batch_size=gen_batch_size,
        context_length=context_length,
        stride=stride,
        benchmarks=benchmarks,
        samples_per_suite=samples_per_suite,
        sample_seed=sample_seed,
        confirm_run_code=confirm_run_code,
        apply_chat_template=apply_chat_template,
        fewshot_as_multiturn=fewshot_as_multiturn,
        enable_thinking=enable_thinking,
        think_end_token=think_end_token,
        max_gen_toks=max_gen_toks,
        gen_kwargs=gen_kwargs,
    )
    before = _measure_model(source, source_tokenizer, **options)
    after = _measure_model(converted, converted_tokenizer or source_tokenizer, **options)
    return compare_eval_reports(before, after, output_dir) if before is not None else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("converted", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tasks", nargs="+", default=[])
    parser.add_argument(
        "--benchmarks", nargs="*", choices=STANDARD_BENCHMARKS,
        help="Run the standard suites. MATH-500 uses the lm-eval math extra.",
    )
    parser.add_argument("--samples-per-suite", type=int, default=500,
                        help="Questions per suite (0 evaluates every question)")
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--confirm-run-code", action="store_true")
    parser.add_argument("--source-only", action="store_true")
    parser.add_argument("--source-report", type=Path)
    parser.add_argument("--uncheatable", nargs="*", type=Path)
    parser.add_argument("--num-fewshot", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--gen-batch-size", type=int,
        help="Per-GPU batch size for generative suites (defaults to --batch-size)",
    )
    parser.add_argument("--context-length", type=int, help="Override the evaluation context length")
    parser.add_argument(
        "--apply-chat-template", action="store_true",
        help="Format prompts as chat and select the instruct task variants",
    )
    parser.add_argument("--fewshot-as-multiturn", action="store_true")
    parser.add_argument(
        "--enable-thinking", action=argparse.BooleanOptionalAction, default=False,
        help="Enable reasoning for generative tasks with --apply-chat-template",
    )
    parser.add_argument(
        "--think-end-token", help="Thinking delimiter (defaults to </think> with thinking enabled)",
    )
    parser.add_argument(
        "--max-gen-toks", type=int, help="Override the tasks' generation token budget",
    )
    parser.add_argument(
        "--gen-kwargs", help="lm-eval generation options as comma-separated key=value pairs",
    )
    parser.add_argument("--stride", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    paths = [DEFAULT_UNCHEATABLE_PATH] if args.uncheatable == [] else args.uncheatable
    benchmarks = tuple(STANDARD_BENCHMARKS) if args.benchmarks == [] else args.benchmarks
    if not args.tasks and not benchmarks and paths is None:
        parser.error("Provide --benchmarks, --tasks, or --uncheatable")
    if benchmarks and (args.tasks or args.limit is not None):
        parser.error("--benchmarks uses --samples-per-suite instead of --tasks or --limit")
    if args.samples_per_suite < 0:
        parser.error("--samples-per-suite must be nonnegative")
    if args.max_gen_toks is not None:
        if args.max_gen_toks <= 0:
            parser.error("--max-gen-toks must be positive")
        if args.context_length is not None and args.max_gen_toks >= args.context_length:
            parser.error("--max-gen-toks must be less than --context-length")
    if (args.enable_thinking or args.think_end_token is not None) and not args.apply_chat_template:
        parser.error("--enable-thinking and --think-end-token require --apply-chat-template")
    if benchmarks and {"HumanEval", "MBPP"}.intersection(benchmarks) and not args.confirm_run_code:
        parser.error("HumanEval and MBPP require --confirm-run-code and HF_ALLOW_CODE_EVAL=1")
    if args.source_only and args.source_report:
        parser.error("--source-only and --source-report are mutually exclusive")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        if not args.device.startswith("cuda") or paths is not None:
            parser.error("Distributed evaluation requires CUDA and lm-eval tasks")
        args.device = f"cuda:{int(os.environ['LOCAL_RANK'])}"
        torch.cuda.set_device(args.device)
        dist.init_process_group("gloo", timeout=timedelta(hours=12))

    options = dict(
        tasks=args.tasks,
        dataset_paths=paths,
        num_fewshot=args.num_fewshot,
        limit=args.limit,
        batch_size=args.batch_size,
        gen_batch_size=args.gen_batch_size,
        context_length=args.context_length,
        stride=args.stride,
        benchmarks=benchmarks,
        samples_per_suite=args.samples_per_suite,
        sample_seed=args.sample_seed,
        confirm_run_code=args.confirm_run_code,
        apply_chat_template=args.apply_chat_template,
        fewshot_as_multiturn=args.fewshot_as_multiturn,
        enable_thinking=args.enable_thinking,
        think_end_token=args.think_end_token,
        max_gen_toks=args.max_gen_toks,
        gen_kwargs=args.gen_kwargs,
    )
    rank = dist.get_rank() if dist.is_initialized() else 0
    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    try:
        if args.source_report:
            before = json.loads(args.source_report.read_text()) if rank == 0 else None
        else:
            if rank == 0:
                print("PHASE source", flush=True)
            source = load_source(args.source, dtype=dtype, device=args.device).to(args.device)
            before = _measure_model(source, AutoTokenizer.from_pretrained(args.source), **options)
            del source
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if rank == 0:
                args.output.mkdir(parents=True, exist_ok=True)
                (args.output / "source_eval.json").write_text(json.dumps(before, indent=2) + "\n")
        if args.source_only:
            return
        if rank == 0:
            print("PHASE converted", flush=True)
        load_options = {}
        if dtype == torch.bfloat16:
            torch.cuda.empty_cache()
            load_options.update(device_map={"": args.device}, low_cpu_mem_usage=True)
        converted = Qwen35RWKVForCausalLM.from_pretrained(
            args.converted, dtype=None, **load_options,
        )
        converted.to(args.device)
        if dtype == torch.bfloat16:
            apply_mixed_precision(converted)
        else:
            converted.float()
        after = _measure_model(converted, AutoTokenizer.from_pretrained(args.converted), **options)
        if rank == 0:
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / "converted_eval.json").write_text(json.dumps(after, indent=2) + "\n")
            result = compare_eval_reports(before, after, args.output)
            print(result["markdown"], flush=True)
            print("PHASE complete", flush=True)
    finally:
        if world_size > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
