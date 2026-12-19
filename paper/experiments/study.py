"""Reproduce the paired KL, geometric bounds, lookup and cache measurements."""

import argparse
import json
import os
import time
from pathlib import Path
from statistics import median

import numpy as np
import torch
from transformers import AutoTokenizer
from transformers.utils import logging

from examples.qwen3_5.convert import _load_global_kl_target, load_source

from .compact import compact
from .interventions import intervene, mixers
from .sample import lookup


def layer_bytes(layer):
    tensors = []
    for name in ("keys", "values", "conv_states", "recurrent_states"):
        obj = getattr(layer, name, None)
        tensors.extend(obj.values() if isinstance(obj, dict) else [obj])
    return sum(t.nbytes for t in tensors if isinstance(t, torch.Tensor))


def cache_bytes(cache, indices):
    sizes = [layer_bytes(layer) for layer in cache.layers]
    frontend = getattr(cache, "swa_states", {})
    front = [sum(x.nbytes for x in frontend[i]) if i in frontend else 0 for i in indices]
    total = sum(sizes) + sum(front)
    attention = sum(sizes[i] for i in indices) + sum(front)
    return dict(total=total, attention=attention, backbone=total - attention)


def capacities(student, sample):
    layers = mixers(student)
    layer = layers[0]
    indices = [m.layer_idx for m in layers]
    cache = student.model(input_ids=sample[:, :2048], use_cache=True).cache
    record = cache_bytes(cache, indices)
    front = cache.swa_states[indices[0]]
    components = {name: t.nbytes for name, t in front._asdict().items()}
    budget = record["attention"] // len(layers)
    # A contiguous rolling window needs one cursor. The top-M design also
    # keeps one float score per non-sink key per KV head.
    pair = 2 * layer.num_kv_heads * layer.head_size * front.win_k.element_size()
    score = 4 * layer.num_kv_heads
    usable = budget - 8 - layer.attention_sink_size * pair
    window = usable // pair
    slots = usable // (pair + score) - layer.sliding_window_size
    return dict(window=window, slots=slots, pair=pair, score=score,
                per_layer=budget, layers=len(layers), components=components, **record)


def divergences(teacher, student, source, target, ids):
    result = []
    for t, s, y in zip(source.split(512, 1), target.split(512, 1), ids.split(512, 1), strict=True):
        a = teacher.lm_head(t).float().log_softmax(-1)
        b = student.lm_head(s).float().log_softmax(-1)
        kl = ((a - b) * a.exp()).sum(-1)
        likelihood = b.gather(2, y[..., None]).squeeze(-1)
        original = a.gather(2, y[..., None]).squeeze(-1)
        result.append(torch.stack((kl, -likelihood, -original)))
    kl, loss, base = torch.cat(result, dim=-1)
    return dict(kl=kl.mean().item(), prefix=kl[:, :1412].mean().item(),
                tail=kl[:, 4096:].mean().item(), nll=loss[:, :-1].mean().item(),
                segments=[x.mean().item() for x in kl.split(4096, dim=1)],
                teacher_nll=base[:, :-1].mean().item())


def profile(model, tokens, indices, repeats, decode):
    measurements = []
    for rep in range(repeats + 1):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        t0 = time.perf_counter()
        cache = model(input_ids=tokens, use_cache=True, logits_to_keep=1).cache
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        state = cache_bytes(cache, indices)
        live = torch.cuda.memory_allocated() - baseline
        token = tokens[:, -1:].contiguous()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        for _ in range(decode):
            cache = model(input_ids=token, cache=cache, use_cache=True, logits_to_keep=1).cache
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        peak = torch.cuda.max_memory_allocated() - baseline
        final = cache_bytes(cache, indices)
        if rep:
            measurements.append(dict(prefill_ms=1000 * (t1 - t0),
                                     tok_s=decode * len(tokens) / (t3 - t2),
                                     peak=peak, live=live, final=final["total"], **state))
        del cache
    return {key: median(m[key] for m in measurements) for key in measurements[0]}


@torch.no_grad()
def run(args):
    logging.set_verbosity_error()
    logging.disable_progress_bar()
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.manual_seed(20270104)
    torch.backends.cuda.matmul.allow_tf32 = False
    start = time.monotonic()
    out = args.out / f"rank-{rank}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as stream:
        def emit(**stats):
            row = dict(seconds=round(time.monotonic() - start, 3), **stats)
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            if rank == 0 and stats.get("index", 0) == 0:
                print(str(row)[:450], flush=True)

        teacher = load_source(args.teacher, dtype=torch.bfloat16, device=device,
                              preserve_gdn_precision=True).to(device)
        student = _load_global_kl_target(args.student, teacher, device, torch.bfloat16)
        teacher.requires_grad_(False)
        student.requires_grad_(False)
        student.enable_decode_cuda_graph(False)
        ids = torch.from_numpy(np.load(args.data)).long().to(device)
        budget = capacities(student, ids[:1])
        emit(task="budget", gpu=torch.cuda.get_device_name(), torch=torch.__version__,
             attention=teacher.config._attn_implementation, budget=budget)
        indices = [m.layer_idx for m in mixers(student)]
        if args.kl:
            for i in range(rank, args.kl, world):
                tokens = ids[i:i + 1]
                source = teacher.model(input_ids=tokens, use_cache=False).last_hidden_state
                labels = tokens.roll(-1, dims=1)
                for mode in args.modes:
                    with intervene(student, mode, budget):
                        target = student.model(input_ids=tokens, use_cache=False).last_hidden_state
                    emit(task="kl", mode=mode, index=i,
                         **divergences(teacher, student, source, target, labels))
                    del target
                del source
        if args.certificate:
            for i in range(rank, args.certificate, world):
                with intervene(student, "certificate", budget, count=args.queries,
                               steps=args.steps) as output:
                    student.model(input_ids=ids[i:i + 1], use_cache=False)
                emit(task="certificate", index=i, layers=output)
        if args.lookup:
            tok = AutoTokenizer.from_pretrained(args.teacher)
            for length in args.lengths:
                for i in range(rank, args.lookup, world):
                    prompt, options, label, depth = lookup(tok, length, i)
                    tokens = torch.tensor([prompt], device=device)
                    for mode in args.lookup_modes:
                        net = teacher if mode == "original" else student
                        with intervene(student, mode, budget):
                            logits = net(input_ids=tokens, logits_to_keep=1, use_cache=False).logits
                        scores = logits[0, -1, options].float()
                        emit(task="lookup", length=length, index=i, depth=depth, mode=mode,
                             label=label, choice=scores.argmax().item(),
                             nll=-scores.log_softmax(-1)[label].item())
        if args.profile:
            for length in args.lengths:
                tokens = ids.flatten()[:length * args.batch].reshape(args.batch, length)
                if args.compact:
                    for mode in ("window", "larger"):
                        with compact(student, mode, budget):
                            stats = profile(student, tokens, indices, args.profile, args.decode)
                        assert stats["total"] <= budget["total"]
                        emit(task="profile", length=length, batch=args.batch, mode=mode, **stats)
                    continue
                for mode, model in [("original", teacher), ("dual", student)]:
                    stats = profile(model, tokens, indices, args.profile, args.decode)
                    emit(task="profile", length=length, batch=args.batch, mode=mode, **stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("student", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--kl", type=int, default=0)
    parser.add_argument("--certificate", type=int, default=0)
    parser.add_argument("--queries", type=int, default=64)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--lookup", type=int, default=0)
    parser.add_argument("--profile", type=int, default=0)
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--decode", type=int, default=64)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--lengths", type=int, nargs="+", default=[4096, 8192, 16384, 32768])
    parser.add_argument("--lookup-modes", nargs="+",
                        default=["original", "dual", "window", "larger"])
    parser.add_argument("--modes", nargs="+", default=[
        "dual", "slots", "signed", "positive", "window", "larger", "mass", "content", "both",
    ])
    run(parser.parse_args())


if __name__ == "__main__":
    main()
