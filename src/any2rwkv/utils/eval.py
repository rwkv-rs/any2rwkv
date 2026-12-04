"""Standard lm-eval and compression-based language model evaluation."""

import json
import math
from collections import defaultdict
from collections.abc import Mapping
from numbers import Real
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_UNCHEATABLE_PATH = Path.home() / "Projects/MachineLearning/uncheatable-eval"


def run_lm_eval(
    model,
    tokenizer=None,
    tasks=(),
    *,
    batch_size=1,
    num_fewshot=None,
    limit=None,
    device=None,
    **kwargs,
):
    """Evaluate a checkpoint or live transformers model with EleutherAI HFLM."""
    try:
        from lm_eval import simple_evaluate
        from lm_eval.models.huggingface import HFLM
    except ModuleNotFoundError as error:
        if error.name == "lm_eval":
            raise ImportError("Install the eval group with uv sync --group eval") from error
        raise
    if isinstance(model, Path):
        model = str(model)
    options = {"device": device} if device is not None else {}
    wrapper = HFLM(
        pretrained=model, tokenizer=tokenizer, backend="causal", batch_size=batch_size, **options
    )
    return simple_evaluate(
        model=wrapper, tasks=list(tasks), num_fewshot=num_fewshot, limit=limit, **kwargs
    )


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


def compare_eval_reports(source_report, converted_report, output_dir=None):
    """Compare numeric metrics and optionally write JSON and Markdown reports."""
    source = dict(_numbers(source_report))
    converted = dict(_numbers(converted_report))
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
    if output_dir is not None:
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        (path / "eval_comparison.json").write_text(json.dumps(metrics, indent=2) + "\n")
        (path / "eval_comparison.md").write_text(result["markdown"])
    return result
