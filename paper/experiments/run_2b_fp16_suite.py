"""Paired Qwen3.5-2B evaluation with deployment-precision recurrent writes.

CUDA_VISIBLE_DEVICES=0,1,2,3 python -m paper.experiments.run_2b_fp16_suite --gpus 4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.multiprocessing as mp
from safetensors.torch import load_file
from transformers import AutoTokenizer

from any2rwkv.tmix.micro_dplr import LESSPositiveState, MicroHeadDPLR, _mass_features

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from paper.experiments.check_read import load_teacher
from paper.experiments.group_data import evictions, projections, retain
from paper.experiments.grouped import GroupedState
from paper.experiments.micro_eval import ALL_LAYERS, exact_swa_full
from paper.experiments.sample import lookup
from paper.experiments.study import divergences

PAPER = Path(__file__).resolve().parents[1]
SEED = 20270104
DRAWS = 10_000
CAP = 6780
SINKS = 4
SEGMENTS = {"0-4K": (0, 4096), "4-8K": (4096, 8192),
            "8-16K": (8192, 16384), "16-32K": (16384, 32768)}
DOCUMENTS = {"8k": ("heldout", range(32, 128), 8192), "32k": ("long", range(24), 32768)}
LOOKUPS = {8192: 64, 32768: 32}
OUTPUTS = {"8k": "v2_2b_8k_fp16.json", "32k": "v2_2b_32k_fp16.json",
           "lookup": "v2_2b_lookup.json"}


@dataclass(frozen=True)
class Policy:
    checkpoint: str | None = None
    slots: int = 384
    window: int = 1024
    clamp: int | None = None
    check_less: bool = False


POLICIES = {
    "keep-384": Policy(),
    "keep-415": Policy(slots=415),
    "signed-kl": Policy("signed-kl"),
    "signed-kl-clamp": Policy("signed-kl", clamp=CAP),
    "less-pos": Policy("less-pos"),
    "less-pos-clamp": Policy("less-pos", clamp=CAP),
    "less-pos-fp16": Policy("less-pos", check_less=True),
    "micro-ortho": Policy("micro-ortho"),
    "micro-ortho-clamp": Policy("micro-ortho", clamp=CAP),
    "m0-w1024": Policy(slots=0),
    "m0-w1056": Policy(slots=0, window=1056),
    "m0-micro": Policy("micro-m0", slots=0),
    "m0-m27": Policy(slots=27),
}
MODES = {
    "8k": ("keep-384", "keep-415", "signed-kl", "less-pos", "micro-ortho",
           "m0-w1024", "m0-w1056", "m0-micro", "m0-m27"),
    "32k": ("keep-384", "keep-415", "signed-kl", "signed-kl-clamp", "less-pos",
            "less-pos-clamp", "micro-ortho", "micro-ortho-clamp"),
    "lookup": ("original", "keep-384", "keep-415", "micro-ortho", "micro-ortho-clamp"),
}


def load_nets(args, device):
    factories = {
        "signed-kl": partial(GroupedState, erase=True),
        "less-pos": partial(LESSPositiveState, rank=62),
        "micro-ortho": partial(MicroHeadDPLR, gamma_cap=1.0),
        "micro-m0": partial(MicroHeadDPLR, gamma_cap=1.0),
    }
    needed = {POLICIES[m].checkpoint for t in args.tasks for m in MODES[t] if m != "original"}
    nets = {}
    for name, factory in factories.items():
        if name in needed:
            for i in ALL_LAYERS:
                net = factory()
                net.load_state_dict(load_file(args.ckpt_dir / name / f"{i}.safetensors"))
                nets[name, i] = net.requires_grad_(False).eval().to(device)
    return nets


def beta_stats(nets):
    # _mass_features concatenates [q, log Z_local, log n, 1].
    beta = torch.stack([nets["micro-ortho", i].ratio[:, -2] for i in ALL_LAYERS])
    beta = beta.double().cpu().numpy()
    assert beta.shape == (6, 8)
    added = beta * math.log(31356 / CAP)

    def stats(x):
        return dict(min=float(x.min()), median=float(np.median(x)), max=float(x.max()))

    return dict(heads=beta.size, n_start=CAP, n_end=31356, beta=stats(beta),
                added_logit=stats(added), odds_multiplier=stats(np.exp(added)),
                beta_by_layer=dict(zip(ALL_LAYERS, beta.tolist(), strict=True)))


def segment_slices(start):
    # Query zero in a recurrent readout is the first eviction, at absolute position 1412.
    return {name: slice(max(0, a - start), b - start) for name, (a, b) in SEGMENTS.items()}


def observe_gates(net, start, trajectory):
    effective_gates = net.effective_gates

    def measured(q, logz, counts, read, local):
        gate = effective_gates(q, logz, counts, read, local)
        base = (_mass_features(q, logz, counts) * net.ratio).sum(-1).sigmoid()
        correction = gate[..., None] * (read - local)
        local_norm = local.norm(dim=-1)
        head_local = local.flatten(2).norm(dim=-1)
        metrics = dict(p_base=base, g_eff=gate, read_norm=read.norm(dim=-1),
                       local_norm=local_norm,
                       relative_correction=correction.norm(dim=-1) / (local_norm + 1e-6),
                       head_read_norm=read.flatten(2).norm(dim=-1), head_local_norm=head_local,
                       head_relative_correction=correction.flatten(2).norm(dim=-1)
                       / (head_local + 1e-6))
        for name, sl in segment_slices(start).items():
            means = {k: x[sl].mean() for k, x in metrics.items()}
            trajectory[name] = dict(tokens=len(q[sl]), **means)
        return gate

    return measured


def state_stats(x):
    finite = torch.isfinite(x)
    return dict(max_state_abs=x.abs().masked_fill_(~finite, 0).amax().item(),
                nonfinite_count=(~finite).sum().item())


class Writebacks:
    """Observe the existing scans' FP32 -> storage casts without replaying their recurrences.

    Each scan returns just its final state. In the isolated GPU worker, scope the observer to
    that call. Reduce batches of 512 writes on device to bound scratch space at 32K.
    """

    def __init__(self, dtype, check_less):
        self.dtype = dtype
        self.writes = []
        self.before = [] if check_less else None
        self.peaks = []
        self.counts = []
        self.overflows = []

    def reduce_batch(self):
        writes = torch.stack(self.writes).flatten(1)
        self.writes.clear()
        if self.before is not None:
            # A previously overflowed element can remain infinite for thousands of writes.
            overflow = torch.isfinite(torch.stack(self.before).flatten(1)) & torch.isinf(writes)
            self.overflows.append(overflow.sum(dtype=torch.int32))
            self.before.clear()
        bad = ~torch.isfinite(writes)
        self.counts.append(bad.sum(1, dtype=torch.int32))
        self.peaks.append(writes.abs_().masked_fill_(bad, 0).amax(1))

    @contextmanager
    def capture(self):
        to = torch.Tensor.to

        def observed(x, *args, **kwargs):
            y = to(x, *args, **kwargs)
            if y.dtype == self.dtype and x.dtype == torch.float32 and x.ndim == 3:
                if len(self.writes) == 512:
                    self.reduce_batch()
                self.writes.append(y)
                if self.before is not None:
                    self.before.append(x)
            return y

        with patch.object(torch.Tensor, "to", observed):
            yield

    def summarize(self, state, length, start, trajectory):
        assert state.dtype == self.dtype and self.writes[-1] is state
        self.reduce_batch()
        peaks, counts = torch.cat(self.peaks), torch.cat(self.counts)
        assert len(peaks) == length

        def stats(sl):
            return dict(max_state_abs=peaks[sl].amax().item(),
                        nonfinite_count=counts[sl].sum().item())

        if trajectory:
            for name, sl in segment_slices(start).items():
                trajectory[name].update(stats(sl))
        result = stats(slice(None))
        if self.overflows:
            result["overflow_count"] = torch.stack(self.overflows).sum().item()
        return result


def combine_states(records):
    stats = dict(max_state_abs=max(r["max_state_abs"] for r in records),
                 nonfinite_count=sum(r["nonfinite_count"] for r in records))
    if any("overflow_count" in r for r in records):
        stats["overflow_count"] = sum(r.get("overflow_count", 0) for r in records)
    return stats


def blend(net, policy, key, value, q, logz, local, start, diagnostics):
    trajectory = {}
    if isinstance(net, LESSPositiveState) and not policy.check_less:
        tail, (h, z) = net.parallel_blend(key, value, q, logz, local, clamp_counts=policy.clamp)
        assert h.dtype == z.dtype == torch.float32
        stats = combine_states([state_stats(h), state_stats(z)])
        stats["state_bytes"] = h.nbytes + z.nbytes
        return tail, stats

    signed = isinstance(net, GroupedState)
    observer = Writebacks(torch.bfloat16 if signed else torch.float16, policy.check_less)
    with ExitStack() as stack:
        if diagnostics:
            stack.enter_context(patch.object(net, "effective_gates",
                                             observe_gates(net, start, trajectory)))
        stack.enter_context(observer.capture())
        if signed:
            read, state = net.sequential(key, value, q, dtype=torch.bfloat16, stride=1)
            counts = torch.arange(1, len(q) + 1, device=q.device)
            if policy.clamp is not None:
                counts.clamp_max_(policy.clamp)
            mass = net.gain * net.logits(q, logz, counts).sigmoid()
            tail = torch.lerp(local, read, mass[..., None])
        else:
            tail, state = net.sequential_blend(key, value, q, logz, local,
                                               state_dtype=torch.float16,
                                               clamp_counts=policy.clamp)

    if policy.check_less:
        h, z = state
        assert z.dtype == torch.float32
        stats = observer.summarize(h, len(q), start, trajectory)
        # The positive normalizer increases monotonically.
        stats = combine_states([stats, state_stats(z)])
        stats["state_bytes"] = h.nbytes + z.nbytes
    else:
        stats = observer.summarize(state, len(q), start, trajectory)
        stats["state_bytes"] = state.nbytes
        assert state.nbytes == 65_536
    if diagnostics:
        stats["trajectory"] = {name: {k: float(v) if torch.is_tensor(v) else v
                                      for k, v in row.items()} for name, row in trajectory.items()}
    return tail, stats


class NonfiniteRead(Exception):
    """Stop before a corrupt attention output can enter another layer's eviction policy."""


def attention(layer, policy, net, layers, diagnostics, *, hidden_states, position_embeddings,
              **kwargs):
    q, k, v, gate = projections(layer, hidden_states, position_embeddings)
    if policy.slots:
        local, logz, trace, _, start = retain(q, k, v, policy.slots, policy.window, SINKS)
        if net is not None:
            key, value = evictions(k, v, trace, start)
    else:
        local, logz = exact_swa_full(q, k, v, window=policy.window, sinks=SINKS)
        start = policy.window + SINKS
        if net is not None:
            key, value = (x[0, SINKS:-policy.window].transpose(0, 1).contiguous() for x in (k, v))
    if net is not None:
        tail, stats = blend(net, policy, key, value, q[0, start:], logz[0, start:],
                            local[0, start:], start, diagnostics)
        layers[layer.layer_idx] = stats
        if stats["nonfinite_count"] or not torch.isfinite(tail).all().item():
            raise NonfiniteRead
        local[0, start:] = tail
    return layer.o_proj((local * gate.float()).flatten(2).to(hidden_states)), None


def policy_forward(model, nets, tokens, mode, *, long=False, options=None):
    layers = {}
    try:
        with ExitStack() as stack:
            if mode != "original":
                policy = POLICIES[mode]
                diagnostics = long and policy.checkpoint == "micro-ortho"
                for i in ALL_LAYERS:
                    layer = model.model.layers[i].self_attn
                    net = nets[policy.checkpoint, i] if policy.checkpoint else None
                    forward = partial(attention, layer, policy, net, layers, diagnostics)
                    stack.enter_context(patch.object(layer, "forward", forward))
            if options is None:
                output = model.model(input_ids=tokens, use_cache=False).last_hidden_state
            else:
                logits = model(input_ids=tokens, logits_to_keep=1, use_cache=False).logits
                output = logits[0, -1, options].float()
    except NonfiniteRead:
        output = None
    stats = dict(state_bytes=0, nonfinite_count=0, max_state_abs=0.0, nonfinite=output is None)
    if layers:
        stats.update(combine_states(layers.values()))
        stats["state_bytes"], = {r["state_bytes"] for r in layers.values()}
        if output is None:
            stats["first_nonfinite_layer"] = next(reversed(layers))
        else:
            assert len(layers) == len(ALL_LAYERS)
        if "trajectory" in layers[ALL_LAYERS[0]]:
            stats["trajectory"] = {i: r["trajectory"] for i, r in layers.items()}
    return output, stats


def evaluate_document(task, model, nets, tokens, index, source):
    hidden = model.model(input_ids=tokens, use_cache=False).last_hidden_state
    labels = tokens.roll(-1, dims=1)
    # divergences splits the same hidden tensor into views for each policy. Cache the
    # BF16 logits on this GPU (~15 GiB at 32K), retaining its exact projection sizes.
    logits = {}

    def teacher_head(block):
        offset = block.storage_offset()
        if offset not in logits:
            logits[offset] = model.lm_head(block)
        return logits[offset]

    teacher = SimpleNamespace(lm_head=teacher_head)
    rows = []
    long = task == "32k"
    for mode in MODES[task]:
        target, stats = policy_forward(model, nets, tokens, mode, long=long)
        if target is None:
            scores = dict(kl=None, nll=None, prefix=None, tail=None,
                          teacher_nll=rows[0]["teacher_nll"], segments=[None] * 8)
        else:
            scores = divergences(teacher, model, hidden, target, labels)
            del target
            if rows:
                assert scores["teacher_nll"] == rows[0]["teacher_nll"]
            if not math.isfinite(scores["kl"]) or not math.isfinite(scores["nll"]):
                stats["nonfinite"] = True
        blocks = scores.pop("segments")
        if long:
            scores["seg_kls"] = {
                name: float(np.mean(blocks[a // 4096:b // 4096])) if blocks[0] is not None else None
                for name, (a, b) in SEGMENTS.items()
            }
        rows.append(dict(index=index, source=source, mode=mode, **scores, **stats))

    if task == "8k" and index < 48:
        target, check = policy_forward(model, nets, tokens, "less-pos-fp16")
        check["overflow"] = check["overflow_count"] > 0
        if target is not None:
            scores = divergences(teacher, model, hidden, target, labels)
            check["nonfinite"] = not all(math.isfinite(scores[k]) for k in ("kl", "nll"))
            check.update(kl=scores["kl"], nll=scores["nll"])
        next(r for r in rows if r["mode"] == "less-pos")["fp16_check"] = check
    return rows


def evaluate_documents(task, args, model, nets, rank, device):
    split, indices, length = DOCUMENTS[task]
    data = np.load(args.data_dir / f"{split}.npy", mmap_mode="r")
    meta = json.loads((args.data_dir / f"{split}.json").read_text())
    if data.shape != (len(meta), length) or len(meta) < indices.stop:
        raise ValueError(f"Unexpected {split} shape {data.shape} or metadata count {len(meta)}")
    if task == "8k" and sum(meta[i]["source"] == "math" for i in indices) != 48:
        raise ValueError("Expected 48 math and 48 other held-out documents")
    rows = []
    for i in indices[rank::len(args.gpus)]:
        if hashlib.sha256(data[i].astype("<u4", copy=False)).hexdigest() != meta[i]["digest"]:
            raise ValueError(f"Token digest mismatch for {split}[{i}]")
        ids = torch.tensor(data[i:i + 1].astype(np.int64), device=device)
        rows.extend(evaluate_document(task, model, nets, ids, i, meta[i]["source"]))
        print(f"[rank {rank}] {task} document {i} complete", flush=True)
    return rows


def evaluate_lookup(args, model, nets, rank, device):
    tok = AutoTokenizer.from_pretrained(args.model)
    rows = []
    for length, count in LOOKUPS.items():
        for i in range(rank, count, len(args.gpus)):
            prompt, options, label, depth = lookup(tok, length, i)
            tokens = torch.tensor([prompt], device=device)
            for mode in MODES["lookup"]:
                scores, _ = policy_forward(model, nets, tokens, mode, options=options)
                if scores is None or not torch.isfinite(scores).all().item():
                    raise FloatingPointError(f"Nonfinite lookup scores at {length=} {i=} {mode=}")
                choice = scores.argmax().item()
                rows.append(dict(length=length, index=i, depth=depth, record=depth + 1,
                                 label=label, mode=mode, choice=choice, correct=choice == label,
                                 nll=-scores.log_softmax(-1)[label].item()))
            print(f"[rank {rank}] lookup {length} prompt {i} complete", flush=True)
    return rows


def lookup_summary(rows):
    def summarize(group):
        baseline = {r["index"]: r for r in group if r["mode"] == "keep-415"}
        result = {}
        for mode in MODES["lookup"]:
            sample = [r for r in group if r["mode"] == mode]
            correct = sum(r["correct"] for r in sample)
            differences = [r["correct"] - baseline[r["index"]]["correct"] for r in sample]
            result[mode] = dict(n=len(sample), correct=correct, accuracy=correct / len(sample),
                                nll=float(np.mean([r["nll"] for r in sample])),
                                wins_vs_keep_415=differences.count(1),
                                losses_vs_keep_415=differences.count(-1))
        return result

    result = {}
    for length, n in LOOKUPS.items():
        group = [r for r in rows if r["length"] == length]
        assert len(group) == n * len(MODES["lookup"])
        assert len({(r["index"], r["label"], r["record"]) for r in group}) == n
        result[length] = dict(all=summarize(group), by_record={
            j: summarize([r for r in group if r["record"] == j]) for j in (3, 11, 20, 29)
        })
    return result


def comparisons(task):
    if task == "8k":
        for control in ("keep-384", "keep-415", "signed-kl", "less-pos"):
            yield "micro-ortho", control
        for control in ("m0-w1024", "m0-w1056", "m0-m27"):
            yield "m0-micro", control
    else:
        for mode in MODES[task]:
            if mode != "keep-415":
                yield mode, "keep-415"
            if mode.endswith("-clamp"):
                yield mode, mode.removesuffix("-clamp")
        for mode in ("micro-ortho", "micro-ortho-clamp"):
            for control in ("keep-384", "signed-kl", "signed-kl-clamp", "less-pos",
                            "less-pos-clamp"):
                yield mode, control


def bootstrap(values, draws):
    """Percentile intervals over paired documents, reusing indices across policies."""
    values = values[np.isfinite(values)]
    n = len(values)
    if not n:
        return dict(n=0, mean=None, ci95=None)
    if n not in draws:
        draws[n] = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))
    bounds = np.quantile(values[draws[n]].mean(axis=1), [0.025, 0.975])
    return dict(n=n, mean=float(values.mean()), ci95=bounds.tolist())


def score_summary(task, scores, indices, draws, segment=None):
    def series(mode, key):
        rows = [scores[i, mode] for i in indices]
        return np.array([r["seg_kls"][segment] if segment else r[key] for r in rows], dtype=float)

    metrics = ("kl",) if segment else ("kl", "nll", "teacher_nll", "prefix", "tail")
    values = {m: {k: series(m, k) for k in metrics} for m in MODES[task]}
    means = {m: {k: bootstrap(x, draws) for k, x in v.items()} for m, v in values.items()}
    paired = {}
    for mode, control in comparisons(task):
        pair = {}
        for key in ("kl",) if segment else ("kl", "nll"):
            diff = values[mode][key] - values[control][key]
            valid = diff[np.isfinite(diff)]
            pair[key] = dict(**bootstrap(valid, draws), wins=int((valid < 0).sum()),
                             losses=int((valid > 0).sum()), ties=int((valid == 0).sum()))
        paired.setdefault(mode, {})[control] = pair
    return dict(n=len(indices), means=means, paired=paired)


def trajectory_summary(scores, indices):
    result = {}
    for mode in ("micro-ortho", "micro-ortho-clamp"):
        result[mode] = {}
        for layer in ALL_LAYERS:
            by_segment = {}
            for segment in SEGMENTS:
                rows = [scores[i, mode]["trajectory"][layer][segment] for i in indices
                        if layer in scores[i, mode]["trajectory"]]
                if not rows:
                    continue
                means = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]
                         if k not in ("tokens", "max_state_abs", "nonfinite_count")}
                by_segment[segment] = dict(documents=len(rows), tokens_per_doc=rows[0]["tokens"],
                                           **means, **combine_states(rows))
            result[mode][layer] = by_segment
    return result


def document_summary(task, rows):
    indices = DOCUMENTS[task][1]
    scores = {(r["index"], r["mode"]): r for r in rows}
    assert len(scores) == len(rows) == len(indices) * len(MODES[task])
    draws = {}
    if task == "8k":
        math_ids = [i for i in indices if scores[i, "keep-384"]["source"] == "math"]
        groups = dict(all=indices, math=math_ids, other=[i for i in indices if i not in math_ids])
    else:
        groups = dict(unseen18=range(6, 24), all24=indices)
    result = {}
    for name, ids in groups.items():
        group = dict(full=score_summary(task, scores, ids, draws))
        group["state"] = {}
        for mode in MODES[task]:
            sample = [scores[i, mode] for i in ids]
            group["state"][mode] = dict(state_bytes=sample[0]["state_bytes"],
                                        nonfinite_docs=sum(r["nonfinite"] for r in sample),
                                        **combine_states(sample))
        if task == "32k":
            group["segments"] = {s: score_summary(task, scores, ids, draws, s) for s in SEGMENTS}
            group["trajectory"] = trajectory_summary(scores, ids)
        result[name] = group
    return result


def json_safe(value):
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(x) for x in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def save_task(args, task, rows, nets):
    order = {m: i for i, m in enumerate(MODES[task])}
    rows.sort(key=lambda r: (r.get("length", 0), r["index"], order[r["mode"]]))
    result = dict(task=task, seed=SEED, gamma_cap=1.0, clamp_counts=CAP, rows=rows)
    if task == "lookup":
        result["summary"] = lookup_summary(rows)
    else:
        result["bootstrap"] = dict(draws=DRAWS, seed=SEED, unit="document",
                                   difference="mode minus control", interval="percentile 95%")
        result["state_measurement"] = (
            "Bytes per layer for recurrent state. Peaks and nonfinite element counts cover "
            "rounded writes across layers. LESS FP32 uses the final H and z. Failed scans "
            "stop at the first nonfinite layer. Each estimate reports its finite sample size."
        )
        result["summary"] = document_summary(task, rows)
        if task == "32k":
            result["beta_stats"] = beta_stats(nets)
            result["trajectory_measurement"] = (
                "Post-eviction queries in absolute token segments. Base probabilities average "
                "over query heads. Gates and L2 norms average over heads and 64-wide blocks. "
                "Metrics with the head_ prefix take norms over all 256 channels per query head."
            )
        else:
            checks = {r["index"]: r["fp16_check"] for r in rows if "fp16_check" in r}
            assert set(checks) == set(range(32, 48))
            overflow = sum(c["overflow"] for c in checks.values())
            nonfinite = sum(c["nonfinite"] for c in checks.values())
            result["less_fp16"] = dict(indices=list(checks), n=len(checks),
                                       overflow_docs=overflow, overflow_rate=overflow / len(checks),
                                       nonfinite_docs=nonfinite,
                                       nonfinite_rate=nonfinite / len(checks))
    path = args.out_dir / OUTPUTS[task]
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(json_safe(result), indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
    print(f"Saved {path}", flush=True)


@torch.no_grad()
def worker(rank, args, shards, barrier):
    device = torch.device("cuda", args.gpus[rank])
    torch.cuda.set_device(device)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = load_teacher(args.model, device).requires_grad_(False).eval()
    nets = load_nets(args, device)
    for task in args.tasks:
        if task == "lookup":
            rows = evaluate_lookup(args, model, nets, rank, device)
        else:
            rows = evaluate_documents(task, args, model, nets, rank, device)
        # Only small CPU records cross processes. Save each suite before the next finishes.
        shards[task, rank] = rows
        barrier.wait()
        if rank == 0:
            merged = [r for j in range(len(args.gpus)) for r in shards.pop((task, j))]
            save_task(args, task, merged, nets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("~/Weights/Qwen/Qwen3.5-2B"))
    parser.add_argument("--data-dir", type=Path, default=PAPER / "build/data")
    parser.add_argument("--ckpt-dir", type=Path, default=PAPER / "evidence/grouped")
    parser.add_argument("--out-dir", type=Path, default=PAPER / "build")
    parser.add_argument("--gpus", help="Visible GPU count (default up to 4) or IDs like 0,1,2,3")
    parser.add_argument("--tasks", default="8k,32k,lookup", help="Comma-separated suite names")
    args = parser.parse_args()
    args.tasks = [t.strip() for t in args.tasks.split(",")]
    if set(args.tasks) - MODES.keys() or len(set(args.tasks)) != len(args.tasks):
        parser.error("--tasks must contain unique names from 8k,32k,lookup")
    visible = torch.cuda.device_count()
    if not visible:
        parser.error("No visible CUDA devices")
    if args.gpus is None:
        args.gpus = list(range(min(4, visible)))
    elif args.gpus.isdecimal() and 1 <= int(args.gpus) <= visible:
        args.gpus = list(range(int(args.gpus)))
    else:
        ids = [i.strip() for i in args.gpus.split(",")]
        if len(ids) < 2 or not all(i.isdecimal() and int(i) < visible for i in ids):
            parser.error(f"--gpus must be a count from 1 to {visible} or visible IDs")
        args.gpus = list(map(int, ids))
        if len(set(args.gpus)) != len(args.gpus):
            parser.error("Duplicate GPU IDs")
    for key in ("model", "data_dir", "ckpt_dir", "out_dir"):
        setattr(args, key, getattr(args, key).expanduser())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    world = len(args.gpus)
    with ctx.Manager() as manager:
        mp.spawn(worker, args=(args, manager.dict(), ctx.Barrier(world)), nprocs=world)


if __name__ == "__main__":
    main()
