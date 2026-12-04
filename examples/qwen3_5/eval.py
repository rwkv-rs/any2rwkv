"""Compare Qwen3.5 and a converted Qwen3.5-RWKV checkpoint."""

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer

from any2rwkv.utils.eval import (
    DEFAULT_UNCHEATABLE_PATH,
    compare_eval_reports,
    run_lm_eval,
    run_uncheatable_eval,
)

from .convert import load_source
from .modeling import Qwen35RWKVForCausalLM


def _measure_model(
    model,
    tokenizer,
    *,
    tasks=(),
    dataset_paths=None,
    num_fewshot=None,
    limit=None,
    batch_size=1,
    context_length=2048,
    stride=None,
):
    report = {}
    if tasks:
        report["lm_eval"] = run_lm_eval(
            model,
            tokenizer,
            tasks,
            batch_size=batch_size,
            num_fewshot=num_fewshot,
            limit=limit,
        )["results"]
    if dataset_paths is not None:
        report["uncheatable_eval"] = run_uncheatable_eval(
            model,
            tokenizer,
            dataset_paths,
            context_length=context_length,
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
    context_length=2048,
    stride=None,
):
    options = dict(
        tasks=tasks,
        dataset_paths=dataset_paths,
        num_fewshot=num_fewshot,
        limit=limit,
        batch_size=batch_size,
        context_length=context_length,
        stride=stride,
    )
    before = _measure_model(source, source_tokenizer, **options)
    after = _measure_model(converted, converted_tokenizer or source_tokenizer, **options)
    return compare_eval_reports(before, after, output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("converted", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tasks", nargs="+", default=[])
    parser.add_argument("--uncheatable", nargs="*", type=Path)
    parser.add_argument("--num-fewshot", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--context-length", type=int, default=2048)
    parser.add_argument("--stride", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    paths = [DEFAULT_UNCHEATABLE_PATH] if args.uncheatable == [] else args.uncheatable
    if not args.tasks and paths is None:
        parser.error("Provide --tasks, --uncheatable, or both")

    options = dict(
        tasks=args.tasks,
        dataset_paths=paths,
        num_fewshot=args.num_fewshot,
        limit=args.limit,
        batch_size=args.batch_size,
        context_length=args.context_length,
        stride=args.stride,
    )
    dtype = torch.bfloat16 if "cuda" in args.device else torch.float32
    source = load_source(args.source, dtype=dtype).to(args.device)
    before = _measure_model(source, AutoTokenizer.from_pretrained(args.source), **options)
    del source
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    converted = Qwen35RWKVForCausalLM.from_pretrained(args.converted, dtype=dtype).to(args.device)
    after = _measure_model(converted, AutoTokenizer.from_pretrained(args.converted), **options)
    compare_eval_reports(before, after, args.output)


if __name__ == "__main__":
    main()
