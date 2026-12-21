"""Layerwise fitting and paired evaluation for MicroHeadDPLR and LESSPositiveState."""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import time
from collections import defaultdict, deque
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import asdict, dataclass
from functools import partial
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from any2rwkv.tmix.micro_dplr import LESSPositiveState, MicroHeadDPLR, chunk_dplr_scan

from .analyze import (
    P0_EXTRA_SLOTS,
    P0_SHARED_START,
    micro_results,
    p0_decomposition_metrics,
    p0_token_metrics,
    summarize_cot_buckets,
)
from .check_read import load_teacher
from .group_data import (
    evictions,
    global_attention_layers,
    load_p0_teacher,
    p0_byte_budget,
    projections,
    retain,
    rotary_embeddings,
)
from .grouped import GroupedState
from .interventions import dense_far
from .sample import (
    P0_NATURAL_MANIFEST,
    build_p0_natural_split,
    dataset_fingerprint,
    load_natural_jsonl,
    paired_lookup_prompts,
    verify_p0_fingerprint,
)
from .study import divergences

ALL_LAYERS = [3, 7, 11, 15, 19, 23]
CHUNK = 32
# Keep the exact cap used when fitting and scoring the archived checkpoints.
ARCHIVE_GAMMA = 1.0 - 1e-6


P0_SEEDS = (20270104, 20270105, 20270106)
P0_DEV_LAYER_INDICES = tuple(range(0, 8))
P0_DEV_READOUT_INDICES = tuple(range(8, 16))
P0_VT_LENGTHS = {"vt_32k": 32768, "vt_128k": 131072}
P0_LM_SPLITS = (*P0_VT_LENGTHS, "math500_think", "sanity")
SANITY_SUITES = ("MMLU", "MMLU-Pro", "HumanEval", "MBPP")
P0_LOCKED_TEST_SPLITS = frozenset({
    "8k_32", "32k_24", "64k_12", "musique_32", "multifieldqa_32", "id_64_pairs",
    "128k", *P0_LM_SPLITS, "hardware",
})
P0_ARMS = (
    "teacher", "kv384", "kv415", "scale415_transfer", "scale415_fit",
    "kda384", "rwkv384", "zero_read_384",
)
P0_FIT_ARMS = ("scale415_fit", "kda384", "rwkv384")
P0_RESCUE_FIELDS = ("ortho_read", "alpha_local_only", "dynamic_gate", "w_logit_max",
                    "multiscale_decay", "rank")


def shared_alignment_positions(seq_len, count=512, *, seed, step, start=P0_SHARED_START):
    """Use a private, device-independent stream regardless of model initialization."""
    if seq_len - start < count:
        raise ValueError("Too few shared eviction positions")
    # CPU randperm uses the low seed bits. Keep all 32 KL steps distinct across seeds.
    rng = torch.Generator().manual_seed(seed * 32 + step)
    return torch.randperm(seq_len - start, generator=rng)[:count] + start


def _p0_slots(arm, base_slots, rank):
    if not isinstance(rank, int) or rank not in P0_EXTRA_SLOTS:
        raise ValueError(f"Invalid deployment rank: {rank}")
    return base_slots + P0_EXTRA_SLOTS[rank] if "415" in arm else base_slots


@dataclass(frozen=True)
class P0DeploymentSpec:
    model_family: str
    arm: str
    mode: str = "ortho_dplr"
    readout_mode: str = "learned"
    count_mode: str = "raw"
    cap: int | None = None
    linear_scale: float = 0.4
    decoupled_gate: bool = False
    count_free: bool = False
    slots: int = 384
    seed: int = P0_SEEDS[0]
    base_slots: int = 384
    ortho_read: bool = False
    alpha_local_only: bool = False
    dynamic_gate: bool = True
    w_logit_max: float = -3.0
    multiscale_decay: bool = False
    rank: int = 64

    @classmethod
    def for_arm(cls, family, arm, *, base_slots=384, rank=64, **options):
        slots = _p0_slots(arm, base_slots, rank)
        defaults = dict(slots=slots, base_slots=base_slots, rank=rank)
        if arm == "kda384":
            defaults.update(mode="kda")
        if arm == "scale415_transfer":
            defaults.update(readout_mode="linear")
        elif arm == "scale415_fit":
            defaults.update(readout_mode="zero_read", cap=8192 - (4 + 1024 + slots))
        elif arm == "zero_read_384":
            defaults.update(readout_mode="zero_read")
        return cls(family, arm, **(defaults | options))

    @property
    def shared_eviction_start(self):
        return 4 + 1024 + self.base_slots + P0_EXTRA_SLOTS[self.rank]

    def report_fields(self):
        fields = asdict(self)
        # Preserve the original P0 plan and checkpoint schema for default deployments.
        for name in ("base_slots", *P0_RESCUE_FIELDS):
            if fields[name] == getattr(type(self), name):
                del fields[name]
        return fields

    @property
    def local_only(self):
        return self.arm in ("scale415_transfer", "scale415_fit")


def require_frozen_deployment(spec, split):
    if split in P0_LOCKED_TEST_SPLITS:
        if not isinstance(spec, P0DeploymentSpec):
            raise ValueError(f"{split} requires a frozen P0DeploymentSpec")
        modes = ("ortho_dplr",)
        if spec.arm == "kda384":
            modes = ("kda",)
        elif spec.arm in ("rwkv384", "zero_read_384"):
            modes = ("ortho_dplr", "dir_dplr")
        if (spec.model_family not in ("qwen", "lfm3") or spec.arm not in P0_ARMS
                or isinstance(spec.base_slots, bool) or isinstance(spec.cap, bool)
                or not isinstance(spec.base_slots, int) or spec.base_slots <= 0
                or not isinstance(spec.slots, int)
                or spec.slots != _p0_slots(spec.arm, spec.base_slots, spec.rank)
                or spec.readout_mode not in ("learned", "linear", "zero_read")
                or spec.count_mode not in ("raw", "neff_unit", "neff_unit_groupmean", "neff_eta")
                or spec.mode not in modes
                or (spec.arm == "zero_read_384" and spec.readout_mode != "zero_read")
                or (spec.arm == "scale415_transfer"
                    and (spec.readout_mode != "linear" or spec.cap is not None))
                or (spec.local_only and (spec.decoupled_gate or spec.count_mode != "raw"))
                or (spec.cap is not None and (not isinstance(spec.cap, int) or spec.cap <= 0))
                or not all(isinstance(flag, bool) for flag in (
                    spec.decoupled_gate, spec.count_free, spec.ortho_read, spec.alpha_local_only,
                    spec.dynamic_gate, spec.multiscale_decay,
                ))
                or isinstance(spec.w_logit_max, bool)
                or not isinstance(spec.w_logit_max, (int, float))
                or not math.isfinite(spec.w_logit_max)
                or not isinstance(spec.linear_scale, (float, int))
                or not 0 <= spec.linear_scale <= 1
                or spec.seed not in P0_SEEDS):
            raise ValueError(f"Invalid deployment for {split}: {spec}")
    return spec


@dataclass(frozen=True)
class P0CostRecord:
    stage: str
    data_source: str
    unique_tokens: int
    kl_positions: int
    steps: int
    trainable_params: int
    gpu_count: int
    wall_seconds: float
    gpu_minutes: float
    peak_vram_bytes: int
    arm: str | None = None
    seed: int | None = None

    @property
    def within_30min_budget(self):
        return self.wall_seconds <= 1800.0


def p0_tail(net, spec, key, value, query, logz, local, *, cache=None, train=False,
            diagnostics=None):
    """One readout for layer prefill, compact decode and differentiable KL alignment."""
    # zero_read_384 freezes the gate on the real read before suppressing its contribution.
    options = dict(readout_mode=spec.readout_mode, linear_scale=spec.linear_scale, freeze_gate=True)
    if isinstance(net, LESSPositiveState):
        return net.parallel_blend(key, value, query, logz, local)[0]
    if train and not spec.local_only:
        return net.parallel_blend(key, value, query, logz, local, clamp_counts=spec.cap,
                                  **options)[0]
    blocks = local.float().unflatten(-1, (net.blocks, net.dv))
    if cache is None:
        cache = {}
    if spec.local_only:
        reads = torch.zeros_like(blocks)
        counts = torch.arange(1, len(query) + 1, device=query.device) + cache.get("count", 0)
    else:
        reads, state, counts = net.sequential_reads(
            key, value, query, count_mode=spec.count_mode, initial_state=cache.get("state"),
            initial_count=cache.get("count"),
        )
        cache["state"] = state
        if diagnostics is not None:
            writes = net.write_diagnostics(key, state=state)
            diagnostics.update({k: v if math.isfinite(v) else None for k, v in writes.items()})
            diagnostics["state_bytes"] = state.numel() * state.element_size()
    cache["count"] = counts[-1:].clone()
    counts = net.format_counts(counts, count_mode=spec.count_mode, clamp_counts=spec.cap)
    return net.blend_reads(query, logz, counts, reads, blocks, **options)


@torch.no_grad()
def evaluate_p0_read_interventions(model, tokens, spec, nets, *, doc_ids=None):
    """Replay adjacent pairs of development documents on teacher inputs at chunk ends."""
    if len(tokens) % 2:
        raise ValueError("Read interventions require pairs of development documents")
    if doc_ids is None:
        doc_ids = range(len(tokens))
    hidden = capture(model, tokens, model.device)
    rows = []
    for idx, net in nets.items():
        layer = model.model.layers[idx].self_attn

        def inputs(x, shared_length):
            x = x.to(model.device)
            pos = torch.arange(x.size(1), device=x.device)[None]
            q, k, v, out_gate = projections(layer, x, rotary_embeddings(model, x, pos))
            local, logz, trace, geom, start = retain(q, k, v, slots=spec.slots)
            key, value = evictions(k, v, trace, start)
            reads, state, counts = net.sequential_reads(
                key, value, q[0, start:], count_mode=spec.count_mode,
            )
            at = torch.arange(start + CHUNK - 1, shared_length, CHUNK, device=x.device)
            info = SimpleNamespace(log_z=logz, trace=trace)
            mass, far = dense_far(geom, (None, None, None, q, k, v, info), at)
            reads = reads[at - start]
            local = local[0, at].reshape_as(reads)
            counts = net.format_counts(
                counts[at - start], count_mode=spec.count_mode, clamp_counts=spec.cap,
            )
            gates = net.effective_gates(q[0, at], logz[0, at], counts, reads, local,
                                        readout_mode=spec.readout_mode,
                                        linear_scale=spec.linear_scale)
            alpha, beta = gates if isinstance(gates, tuple) else (gates, gates)
            return dict(local=local, far=far[0].reshape_as(reads), mass=mass[0], read=reads,
                        gate_alpha=alpha, gate_beta=beta, out_gate=out_gate[0, at],
                        o_proj=layer.o_proj, writes=net.write_diagnostics(key, state=state))

        for i in range(0, len(tokens), 2):
            # Compare all four interventions at exactly the same complete chunk ends.
            documents = hidden[idx][i:i + 2]
            shared_length = min(x.size(1) for x in documents)
            if shared_length < 4 + 1024 + spec.slots + CHUNK:
                continue
            pair = [inputs(x, shared_length) for x in documents]
            for j, case in enumerate(pair):
                donor = pair[1 - j]["read"]
                writes = case.pop("writes")
                results = {}
                for action in ("none", "zero", "permute", "ortho"):
                    read = net.intervene_reads(case["read"], case["local"], action, donor)
                    results[action] = p0_decomposition_metrics(**(case | {"read": read}))
                rows.append(dict(layer=idx, arm=spec.arm, seed=spec.seed, doc_id=doc_ids[i + j],
                                 donor=doc_ids[i + 1 - j], writes=writes, interventions=results))
    return rows


def _p0_forward(layer, spec, net, traces, diagnostics, train, *,
                hidden_states, position_embeddings, **kwargs):
    q, k, v, gate = projections(layer, hidden_states, position_embeddings)
    local, logz, trace, _, start = retain(q, k, v, slots=spec.slots)
    if traces is not None:
        traces[layer.layer_idx] = SimpleNamespace(final=trace.final, win_sal=trace.win_sal)
    if net is not None and q.size(1) > start:
        key, value = (None, None) if spec.local_only else evictions(k, v, trace, start)
        stats = {} if diagnostics is not None else None
        tail = p0_tail(net, spec, key, value, q[0, start:], logz[0, start:], local[0, start:],
                       train=train, diagnostics=stats)
        if diagnostics is not None and stats:
            diagnostics[layer.layer_idx] = stats
        local = torch.cat((local[:, :start], tail[None]), dim=1)
    return layer.o_proj((local * gate.float()).flatten(2).to(hidden_states)), None


@contextmanager
def p0_policy(model, spec, nets, *, traces=None, diagnostics=None, train=False):
    """Patch only global attention. All other operators retain the teacher implementation."""
    with ExitStack() as stack:
        if spec.arm != "teacher":
            for idx in global_attention_layers(model):
                layer = model.model.layers[idx].self_attn
                net = None if spec.arm in ("kv384", "kv415") else nets[idx]
                fn = partial(_p0_forward, layer, spec, net, traces, diagnostics, train)
                stack.enter_context(patch.object(layer, "forward", fn))
        yield


def classify_swapped_positions(traces_by_layer, prompt_len, swapped_positions):
    """Decode the final salient bank's padded indices plus sinks and the live window."""
    by_layer = {}
    for idx, trace in traces_by_layer.items():
        window = trace.win_sal.size(-1)
        bank = trace.final[0] - trace.final.size(-1) - window
        by_layer[idx] = [
            [p < 4 or p >= prompt_len - window or p in group for p in swapped_positions]
            for group in bank.tolist()
        ]
    retained = [any(group[i] for layer in by_layer.values() for group in layer)
                for i in range(len(swapped_positions))]
    return dict(retained_by_layer=by_layer, retained_any_layer=retained,
                target_retained_any_layer=retained[0], target_evicted_all_layers=not retained[0])


@torch.no_grad()
def evaluate_p0_id_pairs(model, prompts, spec, nets=None):
    """Score eight-way choices and retain each original question as a bootstrap cluster."""
    require_frozen_deployment(spec, "id_64_pairs")
    rows, clusters = [], []
    for item in prompts:
        traces = {}
        ids = torch.tensor([item["prompt"]], device=model.device)
        with p0_policy(model, spec, nets, traces=traces):
            logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits
        logp = logits[0, -1, item["options"]].float().log_softmax(-1)
        swapped = item["swapped_positions"]
        if spec.arm == "teacher":
            groups = model.config.get_text_config().num_key_value_heads
            retention = dict(
                retained_by_layer={i: [[True, True] for _ in range(groups)]
                                   for i in global_attention_layers(model)},
                retained_any_layer=[True, True], target_retained_any_layer=True,
                target_evicted_all_layers=False,
            )
        else:
            retention = classify_swapped_positions(traces, ids.size(1), swapped)
        label, prediction = item["label"], logp.argmax().item()
        rows.append(dict(cluster_id=item["cluster_id"], sample=item["sample"], depth=item["depth"],
                         variant=item["variant"], swapped_positions=swapped, arm=spec.arm,
                         seed=spec.seed, label=label, prediction=prediction,
                         correct=prediction == label, target_nll=-logp[label].item(), **retention))
    for orig, swap in zip(rows[::2], rows[1::2], strict=True):
        assert orig["cluster_id"] == swap["cluster_id"]
        assert (orig["variant"], swap["variant"]) == ("orig", "swap")
        clusters.append(dict(
            cluster_id=orig["cluster_id"], arm=spec.arm, seed=spec.seed,
            orig_correct=orig["correct"], swap_correct=swap["correct"],
            both_correct=orig["correct"] and swap["correct"],
            correct=(orig["correct"] + swap["correct"]) / 2,
            target_nll=(orig["target_nll"] + swap["target_nll"]) / 2,
            target_retained_any_layer=orig["target_retained_any_layer"]
            or swap["target_retained_any_layer"],
            target_evicted_all_layers=orig["target_evicted_all_layers"]
            and swap["target_evicted_all_layers"],
        ))
    return dict(id_rows=rows, clusters=clusters,
                accuracy=float(np.mean([r["correct"] for r in rows])),
                both_correct=float(np.mean([c["both_correct"] for c in clusters])),
                target_nll=float(np.mean([r["target_nll"] for r in rows])))


def _document_metrics(model, reference, hidden, ids, *, shared_start=P0_SHARED_START):
    values = []
    for x, y, target in zip(reference.split(256, 1), hidden.split(256, 1),
                            ids.roll(-1, dims=1).split(256, 1), strict=True):
        p = model.lm_head(x).float().log_softmax(-1)
        q = p if reference is hidden else model.lm_head(y).float().log_softmax(-1)
        kl = (p.exp() * (p - q)).sum(-1)
        nll, teacher = (-z.gather(-1, target[..., None]).squeeze(-1) for z in (q, p))
        values.append(torch.stack((kl, nll, teacher)))
    scores = torch.cat(values, -1)
    bad = (~scores.isfinite()).sum().item()
    if bad:
        return dict(kl=None, nll=None, teacher_nll=None, segments={}, nonfinite_count=bad)
    return dict(**p0_token_metrics(*scores.cpu().numpy(), shared_start=shared_start),
                nonfinite_count=0)


@torch.no_grad()
def evaluate_p0_natural(model, documents, deployments):
    """Evaluate a mapping of frozen specs to per-layer nets, sharing each teacher forward."""
    cfg = model.config.get_text_config()
    rank = max((s.rank for s in deployments if s.arm in ("rwkv384", "zero_read_384", "kda384")),
               default=64)
    stability = dict(**p0_byte_budget(cfg, rank=rank), nonfinite_count=0)
    if rank != 64:
        stability["rank"] = rank
    stability["budget_bytes"] = stability["state_bytes"]
    recurrent = (
        net for spec, nets in deployments.items() if nets and not spec.local_only
        for net in nets.values() if isinstance(net, MicroHeadDPLR)
    )
    stability["state_bytes"] = max((net.persistent_bytes() for net in recurrent), default=0)
    rows = []
    for doc in documents:
        for spec in deployments:
            require_frozen_deployment(spec, doc["split"])
        ids = torch.tensor([doc["ids"]], device=model.device)
        reference = model.model(input_ids=ids, use_cache=False).last_hidden_state
        for spec, nets in deployments.items():
            diagnostics = {}
            if spec.arm == "teacher":
                hidden = reference
            else:
                with p0_policy(model, spec, nets, diagnostics=diagnostics):
                    hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
            stats = _document_metrics(model, reference, hidden, ids,
                                      shared_start=spec.shared_eviction_start)
            stability["nonfinite_count"] += stats["nonfinite_count"]
            for d in diagnostics.values():
                stability["nonfinite_count"] += d.get("nonfinite_count", 0)
                stability["state_bytes"] = max(stability["state_bytes"], d.get("state_bytes", 0))
            rows.append(dict(doc_id=doc["doc_id"], domain=doc["domain"], split=doc["split"],
                             source=doc["source"], length=ids.size(1), seed=spec.seed,
                             arm=spec.arm, diagnostics=diagnostics, **stats))
    return dict(rows=rows, stability=stability)


def exact_swa_full(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    window: int = 1024,
    sinks: int = 4,
    block: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Sink(sinks) + Sliding Window(window) attention with O(block * window) memory."""
    _, length, heads, dim = q.shape
    groups = k.size(2)
    rep = heads // groups
    scale = dim**-0.5
    kf = k[0].repeat_interleave(rep, dim=1).float()
    vf = v[0].repeat_interleave(rep, dim=1).float()
    qf = q[0].float()
    out = torch.empty(length, heads, dim, dtype=torch.float32, device=q.device)
    logz = torch.empty(length, heads, dtype=torch.float32, device=q.device)
    k_sink, v_sink = kf[:sinks], vf[:sinks]

    for t0 in range(0, length, block):
        t1 = min(length, t0 + block)
        q_blk = qf[t0:t1]
        pos_q = torch.arange(t0, t1, device=q.device)[:, None]
        k_start = max(sinks, t0 - window + 1)
        k_cat = torch.cat([k_sink, kf[k_start:t1]], dim=0)
        v_cat = torch.cat([v_sink, vf[k_start:t1]], dim=0)
        pos_k = torch.cat(
            [torch.arange(0, sinks, device=q.device), torch.arange(k_start, t1, device=q.device)],
        )[None, :]
        mask = (pos_k <= pos_q) & ((pos_k < sinks) | (pos_k > pos_q - window))
        scores = (torch.einsum("qhd,khd->qhk", q_blk, k_cat) * scale).masked_fill(
            ~mask[:, None, :],
            -torch.inf,
        )
        lz = scores.logsumexp(-1)
        probs = (scores - lz[..., None]).exp()
        out[t0:t1] = torch.einsum("qhk,khd->qhd", probs, v_cat)
        logz[t0:t1] = lz
    return out.unsqueeze(0), logz.unsqueeze(0)


def make_eval_patch(
    layer,
    mode: str,
    net=None,
    *,
    slots: int = 384,
    window: int = 1024,
    sinks: int = 4,
    clamp_counts: int | None = None,
    use_fp16_seq: bool = False,
):
    def forward_fn(*, hidden_states, position_embeddings, **kwargs):
        q, k, v, gate = projections(layer, hidden_states, position_embeddings)
        if mode in ("m0_kv", "m0_micro"):
            local, logz = exact_swa_full(q, k, v, window=window, sinks=sinks)
            start = window + sinks
            if mode == "m0_micro" and q.size(1) > start:
                key_ev = k[0, sinks : q.size(1) - window].transpose(0, 1).contiguous()
                val_ev = v[0, sinks : q.size(1) - window].transpose(0, 1).contiguous()
        elif mode in ("salience_kv", "salience_orig_grouped", "salience_micro", "salience_less"):
            local, logz, trace, _, start = retain(q, k, v, slots=slots, window=window, sinks=sinks)
            if mode != "salience_kv" and q.size(1) > start:
                key_ev, val_ev = evictions(k, v, trace, start)
        else:
            raise ValueError(mode)

        if mode in ("m0_micro", "salience_micro", "salience_less") and q.size(1) > start:
            args = (key_ev, val_ev, q[0, start:], logz[0, start:], local[0, start:])
            if use_fp16_seq:
                tail, _ = net.sequential_blend(
                    *args, state_dtype=torch.float16, clamp_counts=clamp_counts,
                )
            elif mode == "salience_less":
                tail, _ = net.parallel_blend(*args, clamp_counts=clamp_counts)
            else:
                tail, _ = net.parallel_blend(*args, chunk=32, s_batch=32, clamp_counts=clamp_counts)
            local[0, start:] = tail
        elif mode == "salience_orig_grouped" and q.size(1) > start:
            q_ev = q[0, start:]
            out_r = net.parallel(key_ev, val_ev, q_ev)
            counts = torch.arange(1, len(q_ev) + 1, device=q.device)
            if clamp_counts is not None:
                counts = counts.clamp_max(clamp_counts)
            mass = net.gain * net.logits(q_ev, logz[0, start:], counts).sigmoid()
            local[0, start:] = torch.lerp(local[0, start:], out_r, mass[..., None])
        return layer.o_proj((local * gate.float()).flatten(2).to(hidden_states)), None

    return forward_fn


@torch.no_grad()
def capture(model, tokens, device):
    layers = global_attention_layers(model)
    hidden = {idx: [] for idx in layers}
    with ExitStack() as stack:
        for idx in layers:

            def hook(module, args, kwargs, index=idx):
                x = args[0] if args else kwargs["hidden_states"]
                hidden[index].append(x.detach().cpu())

            layer = model.model.layers[idx].self_attn
            stack.enter_context(layer.register_forward_pre_hook(hook, with_kwargs=True))
        for row in tokens:
            model.model(
                input_ids=torch.tensor(row, dtype=torch.long, device=device)[None], use_cache=False
            )
    return hidden


def window_targets(q, k, v, idx, window=1024, sinks=4):
    rep = q.size(2) // k.size(2)
    key, value = (x[0].repeat_interleave(rep, dim=1).float() for x in (k, v))
    logits = torch.einsum("qhd,khd->hqk", q[0, idx].float(), key) * q.size(-1) ** -0.5
    pos = torch.arange(k.size(1), device=k.device)[None]
    causal = pos <= idx[:, None]
    kept = (pos < sinks) | (pos > idx[:, None] - window)

    def part(mask):
        scores = logits.masked_fill(~mask[None], -torch.inf)
        z = scores.logsumexp(-1)
        return torch.einsum("hqk,khd->qhd", (scores - z[..., None]).exp(), value), z.T

    local, logz = part(causal & kept)
    far, far_z = part(causal & ~kept)
    return local, logz, (far_z - logz).sigmoid(), far


@torch.no_grad()
def build_case(layer, rotary, hidden, o_proj, chronological, *, slots=384):
    pos = torch.arange(hidden.size(1), device=hidden.device)[None]
    q, k, v, gate = projections(layer, hidden, rotary(hidden, pos))
    start = 1028 if chronological else 1028 + slots
    idx = torch.arange(start + CHUNK - 1, q.size(1), CHUNK, device=q.device)
    if chronological:
        key, value = (x[0, 4:-1024].transpose(0, 1).contiguous() for x in (k, v))
        local, logz, mass, far = window_targets(q, k, v, idx)
    else:
        local, logz, trace, geom, start = retain(q, k, v, slots=slots)
        key, value = evictions(k, v, trace, start)
        info = SimpleNamespace(log_z=logz, trace=trace)
        mass, far = dense_far(geom, (None, None, None, q, k, v, info), idx)
        local, logz, mass, far = local[0, idx], logz[0, idx], mass[0], far[0]
    target_hd = (far.float() - local.float()) * mass.float()[..., None] * gate[0, idx].float()
    target = F.linear(target_hd.flatten(1), o_proj)
    return dict(
        key=key,
        value=value,
        query=q[0, idx].float(),
        gate=gate[0, idx].float(),
        logz=logz.float(),
        local=local.float(),
        mass=mass,
        q_ev_idx=idx - start,
        target_proj=target,
        target_energy=target.square().sum().item(),
    )


def boundary_blend(net, c, spec=None):
    if spec is not None and spec.local_only:
        blocks = c["local"].unflatten(-1, (net.blocks, net.dv))
        return net.blend_reads(c["query"], c["logz"], c["q_ev_idx"] + 1,
                               torch.zeros_like(blocks), blocks, readout_mode=spec.readout_mode,
                               linear_scale=spec.linear_scale)
    if isinstance(net, LESSPositiveState):
        return net.parallel_blend(
            c["key"], c["value"], c["query"], c["logz"], c["local"], q_indices=c["q_ev_idx"]
        )[0]
    u, eta, log_w, delta = net.writes(c["key"])
    v = c["value"].float().unflatten(-1, (net.blocks, net.dv)).transpose(1, 2).flatten(0, 1)
    states = chunk_dplr_scan(u, v, eta, log_w, delta, chunk=CHUNK)
    raw = net.reads(c["query"]) @ states.unflatten(0, (net.groups, net.blocks))
    read = raw.permute(2, 0, 3, 1, 4).flatten(1, 2)
    local = c["local"].unflatten(-1, (net.blocks, net.dv))
    options = (dict(readout_mode=spec.readout_mode, linear_scale=spec.linear_scale)
               if spec else {})
    return net.blend_reads(c["query"], c["logz"], c["q_ev_idx"] + 1, read, local, **options)


def fit_and_align(args):
    started = time.monotonic()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    p0 = args.stage in P0_FIT_ARMS
    model = load_p0_teacher(args.teacher, device)
    cfg = model.config.get_text_config()
    family = "lfm3" if cfg.model_type == "lfm3" else "qwen"
    seed = args.seed if p0 else P0_SEEDS[0]
    spec = P0DeploymentSpec.for_arm(
        family, args.stage, seed=seed, count_free=args.count_free,
        decoupled_gate=args.decoupled_gate and args.stage != "scale415_fit",
    ) if p0 else None
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    mixed_arr = np.memmap(args.mixed_bin, mode="r", dtype="<u4").reshape(-1, 8192)
    heldout = np.load(args.heldout)
    if family == "lfm3":
        if not p0:
            raise ValueError("Use a P0 fitting stage for LFM3")
        # LFM3 uses its own re-tokenized rows in protocol order.
        if len(mixed_arr) != 48 or len(heldout) < 16:
            raise ValueError("Supply 48 LFM3 mixed rows and at least 16 LFM3 development rows")
        train_idx = list(range(48))
    else:
        mixed = json.loads(args.observations.read_text())["development"]["mixed"]
        train_idx = [r["index"] for r in mixed]
        for row in mixed:
            if hashlib.sha256(mixed_arr[row["index"]]).hexdigest() != row["sha256"]:
                raise ValueError(f"Mixed input mismatch at index {row['index']}")
    if p0:
        calibration = {"mixed_48": mixed_arr[train_idx], "heldout_0_16": heldout[:16]}
        fingerprints = {
            name: (verify_p0_fingerprint(family, name, rows) if family == "qwen"
                   else dataset_fingerprint(rows)) for name, rows in calibration.items()
        }
    if args.cached_6layers and not p0:
        blob = torch.load(args.cached_6layers, map_location="cpu", weights_only=True)
    else:
        blob = dict(
            train=capture(model, mixed_arr[train_idx[:16]], device),
            dev=capture(model, heldout[list(P0_DEV_LAYER_INDICES) if p0
                                       else [0, 2, 4, 6, 1, 3, 5, 7]], device),
        )
    chronological = args.stage == "fit_m0"
    positive = args.stage == "fit_less"
    kda_only = args.stage == "fit_kda"
    nets = torch.nn.ModuleDict()
    layer_stats = {}
    for layer_idx in global_attention_layers(model):
        torch.manual_seed(seed + layer_idx)
        layer_mod = model.model.layers[layer_idx].self_attn
        o_proj = layer_mod.o_proj.weight.detach().float().to(device)

        def cases(split):
            return [
                build_case(layer_mod, partial(rotary_embeddings, model), h.to(device), o_proj,
                           chronological, slots=spec.slots if p0 else 384)
                for h in blob[split].pop(layer_idx)
            ]

        tr_cases, dv_cases = cases("train"), cases("dev")
        if positive:
            net = LESSPositiveState().to(device)
        else:
            src = GroupedState(cfg.num_key_value_heads, cfg.num_attention_heads, cfg.head_dim)
            if family == "lfm3":
                if not spec.count_free:
                    src.initialize_mass(tr_cases, CHUNK)
            else:
                src.load_state_dict(load_file(args.orig_dir / f"{layer_idx}.safetensors"))
            torch.manual_seed(seed + layer_idx)
            mode = spec.mode if p0 else ("kda" if kda_only else "ortho_dplr")
            net = MicroHeadDPLR.from_grouped_state(
                src, mode=mode, gamma_cap=1.0 if p0 else ARCHIVE_GAMMA,
                blocks=cfg.head_dim // 64, decoupled_gate=p0 and spec.decoupled_gate,
                count_free=p0 and spec.count_free,
            ).to(device)
            if p0 and spec.local_only:
                for name, param in net.named_parameters():
                    param.requires_grad_(name in ("ratio", "rel_q_proj", "rel_w"))

        def eval_nmse(cases):
            vals = []
            with torch.no_grad():
                for c in cases:
                    out = boundary_blend(net, c, spec)
                    pred = F.linear(((out - c["local"]) * c["gate"]).flatten(1), o_proj)
                    vals.append(
                        (pred - c["target_proj"]).square().sum().item()
                        / (c["target_energy"] + 1e-12)
                    )
            return float(np.mean(vals))

        lr = 3e-3 if positive else 1.5e-3
        trainable = [p for p in net.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.1)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 64, eta_min=lr * 0.1)
        best_dev = eval_nmse(dv_cases)
        best_sd = copy.deepcopy(net.state_dict())
        for step in range(64):
            c = tr_cases[step % len(tr_cases)]
            out = boundary_blend(net, c, spec)
            pred = F.linear(((out - c["local"]) * c["gate"]).flatten(1), o_proj)
            loss = (pred - c["target_proj"]).square().sum() / (c["target_energy"] + 1e-12)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            if (step + 1) % 16 == 0:
                cur = eval_nmse(dv_cases)
                if cur < best_dev:
                    best_dev = cur
                    best_sd = copy.deepcopy(net.state_dict())
        net.load_state_dict(best_sd)
        layer_stats[str(layer_idx)] = best_dev
        nets[str(layer_idx)] = net
        print(
            f"  [{args.stage} Layer {layer_idx:2d}] dev NMSE = {best_dev:.4f}",
            flush=True,
        )

    def save_fit():
        for name, net in nets.items():
            save_file(net.state_dict(), out_dir / f"{name}.safetensors")
        summary = dict(layerwise_dev_nmse=layer_stats)
        if p0:
            gpu_count = int(device.type == "cuda")
            elapsed = time.monotonic() - started
            cost = P0CostRecord(
                arm=spec.arm, seed=spec.seed, stage=args.stage, data_source="mixed_48",
                unique_tokens=48 * 8192,
                kl_positions=32 * 512, steps=64 * len(nets) + 32,
                trainable_params=sum(p.numel() for p in nets.parameters() if p.requires_grad),
                gpu_count=gpu_count, wall_seconds=elapsed, gpu_minutes=elapsed * gpu_count / 60,
                peak_vram_bytes=torch.cuda.max_memory_allocated(device) if gpu_count else 0,
            )
            summary.update(spec=spec.report_fields(), costs=[asdict(cost)],
                           fingerprints=fingerprints)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    if chronological:
        save_fit()
        return

    torch.manual_seed(seed + 1)
    train_idx = train_idx[16:]

    training_nets = {int(i): net for i, net in nets.items()}
    policy = spec or P0DeploymentSpec("qwen", "rwkv384")

    def kl_step(tokens, positions):
        with torch.no_grad():
            x = model.model(input_ids=tokens, use_cache=False).last_hidden_state[0, positions]
            p = model.lm_head(x).float().log_softmax(-1)
        with p0_policy(model, policy, training_nets, train=True):
            y = model.model(input_ids=tokens, use_cache=False).last_hidden_state[0, positions]
        q_lp = model.lm_head(y).float().log_softmax(-1)
        return (p.exp() * (p - q_lp)).sum(-1).mean()

    trainable = [p for p in nets.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=5e-4, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 32, eta_min=5e-5)
    indices = P0_DEV_READOUT_INDICES if p0 else (0, 1)
    val_ids = [torch.tensor(heldout[i : i + 1].astype(np.int64), device=device) for i in indices]
    val_pos = torch.arange(P0_SHARED_START if p0 else 1412, 8192, 12, device=device)

    with torch.no_grad():
        v0 = [kl_step(vid, val_pos).item() for vid in val_ids]

    def validation_summary(values):
        if p0:
            return f"dev_kl={np.mean(values):.5f}"
        return f"val_math={values[0]:.5f} | val_other={values[1]:.5f}"

    print(f"  [{args.stage} Step  0] {validation_summary(v0)}", flush=True)
    for step in range(32):
        ids = torch.tensor(
            np.array(mixed_arr[train_idx[step] : train_idx[step] + 1], dtype=np.int64),
            device=device,
        )
        positions = (shared_alignment_positions(8192, seed=seed, step=step).to(device) if p0
                     else torch.randperm(8192 - 1412, device=device)[:512] + 1412)
        opt.zero_grad(set_to_none=True)
        sc = kl_step(ids, positions)
        sc.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        sc_val = sc.item()
        del sc
        torch.cuda.empty_cache()
        if (step + 1) % 8 == 0:
            with torch.no_grad():
                vc = [kl_step(vid, val_pos).item() for vid in val_ids]
            print(
                f"  [{args.stage} Step {step + 1:2d}] train_kl={sc_val:.5f}"
                f" {validation_summary(vc)}",
                flush=True,
            )

    save_fit()


@torch.no_grad()
def eval_96_and_32k(args):
    """Run full 96-doc 8K replication (indices 32..127) and full 24-doc 32K evaluation."""
    t0 = time.monotonic()
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = load_teacher(args.teacher, device).eval()

    # Load all checkpoints
    nets_micro = {}
    nets_m0 = {}
    nets_less = {}
    nets_orig = {}
    for layer_id in ALL_LAYERS:
        m = MicroHeadDPLR(gamma_cap=ARCHIVE_GAMMA)
        m.load_state_dict(load_file(args.micro_dir / f"{layer_id}.safetensors"))
        nets_micro[layer_id] = m.to(device).eval()

        m0 = MicroHeadDPLR(gamma_cap=ARCHIVE_GAMMA)
        m0.load_state_dict(load_file(args.m0_dir / f"{layer_id}.safetensors"))
        nets_m0[layer_id] = m0.to(device).eval()

        ls = LESSPositiveState(groups=2, heads=8, width=256, rank=62)
        ls.load_state_dict(load_file(args.less_dir / f"{layer_id}.safetensors"))
        nets_less[layer_id] = ls.to(device).eval()

        og = GroupedState(erase=True)
        og.load_state_dict(load_file(args.orig_dir / f"{layer_id}.safetensors"))
        nets_orig[layer_id] = og.to(device).eval()

    def run_policy(tokens, teacher_x, cfg_fn, segments=None):
        with ExitStack() as stack:
            for layer_id in ALL_LAYERS:
                layer_mod = model.model.layers[layer_id].self_attn
                stack.enter_context(
                    patch.object(
                        layer_mod, "forward", make_eval_patch(layer_mod, **cfg_fn(layer_id))
                    )
                )
            y = model.model(input_ids=tokens, use_cache=False).last_hidden_state
        targets = tokens.roll(-1, dims=1)
        sc = divergences(model, model, teacher_x, y, targets)
        if segments is not None:
            sc["seg_kls"] = {
                name: divergences(model, model, teacher_x[:, a:b], y[:, a:b], targets[:, a:b])["kl"]
                for name, (a, b) in segments.items()
            }
        del y
        return sc

    # ==================== 1) FULL 96-DOC 8K REPLICATION (indices 32..127) ====================
    if args.run_96:
        print(
            "================ FULL 96-DOC 8K PAIRED EVALUATION (heldout[32:128]) ================",
            flush=True,
        )
        heldout = np.load(args.heldout)
        meta = json.loads(args.manifest.read_text())["heldout"]
        cfgs_96 = {
            "keep-384": lambda layer_id: dict(mode="salience_kv", slots=384),
            "keep-415": lambda layer_id: dict(mode="salience_kv", slots=415),
            "signed-kl": lambda layer_id: dict(
                mode="salience_orig_grouped", net=nets_orig[layer_id]
            ),
            "micro-ortho": lambda layer_id: dict(
                mode="salience_micro", net=nets_micro[layer_id], slots=384, window=1024
            ),
            "less-pos": lambda layer_id: dict(
                mode="salience_less", net=nets_less[layer_id], slots=384, window=1024
            ),
            "m0-w1024": lambda layer_id: dict(mode="m0_kv", window=1024),
            "m0-w1056": lambda layer_id: dict(mode="m0_kv", window=1056),
            "m0-m27": lambda layer_id: dict(mode="salience_kv", slots=27, window=1024),
            "m0-micro": lambda layer_id: dict(mode="m0_micro", net=nets_m0[layer_id], window=1024),
        }
        rows_96 = []
        for pos_i, doc_idx in enumerate(range(32, 128)):
            ids = torch.tensor(heldout[doc_idx : doc_idx + 1].astype(np.int64), device=device)
            tx = model.model(input_ids=ids, use_cache=False).last_hidden_state
            for mode, cfg_fn in cfgs_96.items():
                sc = run_policy(ids, tx, cfg_fn)
                rows_96.append(
                    dict(
                        index=doc_idx,
                        source=meta[doc_idx]["source"],
                        mode=mode,
                        kl=sc["kl"],
                        nll=sc["nll"],
                        teacher_nll=sc["teacher_nll"],
                        prefix=sc["prefix"],
                        tail=sc["tail"],
                    )
                )
            del tx
            if (pos_i + 1) % 16 == 0:
                gc.collect()
                torch.cuda.empty_cache()
                print(
                    f"  96-doc progress: {pos_i + 1}/96 ({time.monotonic() - t0:.1f}s)", flush=True
                )

        # FP16 sequential deploy verification on 2 docs (32=math, 33=other)
        fp16_checks = {}
        for doc_idx in (32, 33):
            ids = torch.tensor(heldout[doc_idx : doc_idx + 1].astype(np.int64), device=device)
            tx = model.model(input_ids=ids, use_cache=False).last_hidden_state
            par_m = run_policy(ids, tx, cfgs_96["micro-ortho"])["kl"]
            seq_m = run_policy(
                ids,
                tx,
                lambda layer_id: dict(
                    mode="salience_micro",
                    net=nets_micro[layer_id],
                    slots=384,
                    window=1024,
                    use_fp16_seq=True,
                ),
            )["kl"]
            par_l = run_policy(ids, tx, cfgs_96["less-pos"])["kl"]
            seq_l = run_policy(
                ids,
                tx,
                lambda layer_id: dict(
                    mode="salience_less",
                    net=nets_less[layer_id],
                    slots=384,
                    window=1024,
                    use_fp16_seq=True,
                ),
            )["kl"]
            fp16_checks[str(doc_idx)] = dict(
                micro_par=par_m, micro_fp16=seq_m, less_par=par_l, less_fp16=seq_l
            )
            del tx

        for check in fp16_checks.values():
            for key in ("micro_fp16", "less_fp16"):
                if not np.isfinite(check[key]):
                    check[key] = None
        result = dict(rows=rows_96, fp16_checks=fp16_checks)
        args.out_96.write_text(json.dumps(result, indent=2, allow_nan=False))
        micro_results(args.out_96, args.manifest)

    if args.run_32k:
        print(
            "\n24-document 32K evaluation",
            flush=True,
        )
        long_arr = np.load(args.long_npy)
        segs = {
            "0-4K": (0, 4096),
            "4-8K": (4096, 8192),
            "8-16K": (8192, 16384),
            "16-32K": (16384, 32768),
        }
        cfgs_32k = {
            "keep-384": lambda layer_id: dict(mode="salience_kv", slots=384, window=1024),
            "keep-415": lambda layer_id: dict(mode="salience_kv", slots=415, window=1024),
            "signed-kl": lambda layer_id: dict(
                mode="salience_orig_grouped", net=nets_orig[layer_id], slots=384, window=1024
            ),
            "signed-kl-clamp": lambda layer_id: dict(
                mode="salience_orig_grouped",
                net=nets_orig[layer_id],
                slots=384,
                window=1024,
                clamp_counts=6780,
            ),
            "less-pos": lambda layer_id: dict(
                mode="salience_less", net=nets_less[layer_id], slots=384, window=1024
            ),
            "less-pos-clamp": lambda layer_id: dict(
                mode="salience_less",
                net=nets_less[layer_id],
                slots=384,
                window=1024,
                clamp_counts=6780,
            ),
            "micro-ortho": lambda layer_id: dict(
                mode="salience_micro", net=nets_micro[layer_id], slots=384, window=1024
            ),
            "micro-ortho-clamp": lambda layer_id: dict(
                mode="salience_micro",
                net=nets_micro[layer_id],
                slots=384,
                window=1024,
                clamp_counts=6780,
            ),
        }
        rows_32k = []
        for idx in range(len(long_arr)):
            ids = torch.tensor(long_arr[idx : idx + 1].astype(np.int64), device=device)
            tx = model.model(input_ids=ids, use_cache=False).last_hidden_state
            for mode, cfg_fn in cfgs_32k.items():
                sc = run_policy(ids, tx, cfg_fn, segments=segs)
                rows_32k.append(
                    dict(
                        index=idx,
                        mode=mode,
                        kl=sc["kl"],
                        nll=sc["nll"],
                        teacher_nll=sc["teacher_nll"],
                        seg_kls=sc["seg_kls"],
                    )
                )
                gc.collect()
                torch.cuda.empty_cache()
            del tx
            gc.collect()
            torch.cuda.empty_cache()
            if (idx + 1) % 4 == 0:
                print(
                    f"  32K progress: {idx + 1}/{len(long_arr)} ({time.monotonic() - t0:.1f}s)",
                    flush=True,
                )

        args.out_32k.write_text(json.dumps(dict(rows=rows_32k), indent=2, allow_nan=False))
        micro_results(args.out_32k, args.manifest)


@torch.no_grad()
def evaluate_p0_qa(model, tok, items, spec, nets):
    from .longbench import P0_QA_MAX_GEN, P0_QA_TASKS, greedy_compact, score

    rows = []
    stop = {tok.eos_token_id, tok.pad_token_id}
    for item in items:
        require_frozen_deployment(spec, item["split"])
        tokens = item["lfm3_ids" if spec.model_family == "lfm3" else "ids"]
        ids = torch.tensor([tokens], device=model.device)
        output = greedy_compact(model, None, nets, ids, stop, P0_QA_MAX_GEN,
                                mode=spec.arm, spec=spec)
        answer = tok.decode(output, skip_special_tokens=True).strip()
        f1 = max(score(item["task"], answer, ref) for ref in item["answers"])
        rows.append(dict(task=item["task"], cluster_id=item["cluster_id"], row=item["row"],
                         arm=spec.arm, seed=spec.seed, length=len(tokens), response=answer,
                         f1=f1, truncated=len(output) == P0_QA_MAX_GEN))
    by_task = {}
    for task in P0_QA_TASKS:
        subset = [r for r in rows if r["task"] == task]
        if subset:
            by_task[task] = dict(f1=float(np.mean([r["f1"] for r in subset])),
                                 truncated=sum(r["truncated"] for r in subset))
    return dict(qa_rows=rows, by_task=by_task,
                macro_f1=float(np.mean([s["f1"] for s in by_task.values()])),
                truncated=sum(r["truncated"] for r in rows))


@contextmanager
def _record_cot_token_counts():
    """Match pre-strip token counts to HFLM's answers before it restores request order."""
    from lm_eval.api.model import CacheHook
    from lm_eval.models.huggingface import HFLM

    pending = deque()
    token_counts = defaultdict(deque)
    generate = HFLM._model_generate
    add_partial = CacheHook.add_partial

    def record_generate(self, context, *args, **kwargs):
        cont = generate(self, context, *args, **kwargs)
        width = context.size(1)
        mask = kwargs.get("attention_mask")
        lengths = mask.sum(1).tolist() if mask is not None else [width] * context.size(0)
        eos, pad = self.tokenizer.eos_token_id, self.tokenizer.pad_token_id
        for prompt_len, ids in zip(lengths, cont[:, width:].tolist(), strict=True):
            if eos in ids:
                gen_len = ids.index(eos) + 1
            else:
                while ids and ids[-1] == pad:
                    ids.pop()
                gen_len = len(ids)
            pending.append((int(prompt_len), gen_len))
        return cont

    def record_partial(self, attr, req, res):
        if attr == "generate_until" and pending:
            token_counts[req[0], res].append(pending.popleft())
        return add_partial(self, attr, req, res)

    with (patch.object(HFLM, "_model_generate", record_generate),
          patch.object(CacheHook, "add_partial", record_partial)):
        yield token_counts


def extract_cot_rows(lm_eval_result, tok, *, arm, seed, eviction_start=P0_SHARED_START,
                     task="minerva_math500", metric="math_verify", filter_name="none",
                     token_counts=None):
    """Slice lm-eval's logged generations without re-scoring or retaining their text."""
    rows = []
    for entry in lm_eval_result["samples"][task]:
        if entry["filter"] != filter_name:
            continue
        prompt = entry["arguments"][0][0]
        response = entry["resps"][0][0] if "resps" in entry else entry["filtered_resps"][0]
        counts = token_counts.get((prompt, response)) if token_counts is not None else None
        captured = bool(counts)
        if captured:
            prompt_tokens, gen_tokens = counts.popleft()
        else:
            prompt_tokens = len(tok.encode(prompt, add_special_tokens=False))
            gen_tokens = len(tok.encode(response, add_special_tokens=False))
        total = prompt_tokens + gen_tokens
        score = float(entry[metric])
        row = dict(cluster_id=entry["doc_id"], arm=arm, seed=seed,
                   prompt_tokens=prompt_tokens, gen_tokens=gen_tokens, total_tokens=total,
                   eviction_start=eviction_start, eviction_triggered=total > eviction_start,
                   evicted_tokens=max(0, total - eviction_start), correct=bool(score), score=score)
        # Offline extraction without a recorder keeps the original sample schema.
        if token_counts is not None:
            row["raw_cot_count_captured"] = captured
        rows.append(row)
    return rows


def extract_ruler_vt_rows(lm_eval_result, *, arm, seed, seq_length):
    rows = []
    for entry in lm_eval_result["samples"]["ruler_vt"]:
        score = float(entry.get(str(seq_length), -1))
        if score != -1:
            rows.append(dict(cluster_id=entry["doc_id"], split=f"vt_{seq_length // 1024}k",
                             seq_length=seq_length, arm=arm, seed=seed, score=score, correct=score))
    return rows


def _sanity_rows(report, arm, suites, *, reference_arm="teacher"):
    if not isinstance(report, dict):
        report = json.loads(Path(report).read_text())
    benchmarks = report["benchmarks"]
    return [
        dict(arm=arm, reference_arm=reference_arm, suite=suite, discriminative=False,
             role="short_context_sanity", score=float(benchmarks[suite]["score"]),
             count=benchmarks[suite]["count"])
        for suite in suites if suite in benchmarks
    ]


def import_lm_eval_sanity(source_report, converted_report, *, arm="rwkv384",
                          reference_arm="teacher", suites=SANITY_SUITES):
    """Read paired short-context scores from examples/qwen3_5/eval.py reports."""
    return [
        row for report, name in ((source_report, reference_arm), (converted_report, arm))
        for row in _sanity_rows(report, name, suites, reference_arm=reference_arm)
    ]


def evaluate_p0_lm_eval(model, tok, spec, nets=None, *, split, tokenizer_path=None, limit=None,
                        batch_size=1, max_gen_toks=None, **lm_eval_kwargs):
    """Run the harness on the live deployment and keep just the paired analysis rows."""
    from any2rwkv.utils.eval import run_lm_eval

    from .longbench import compact_policy

    require_frozen_deployment(spec, split)
    tags = dict(arm=spec.arm, seed=spec.seed)
    with compact_policy(model, spec, nets):
        if split in P0_VT_LENGTHS:
            length = P0_VT_LENGTHS[split]
            try:
                from lm_eval.tasks import TaskManager

                manager = TaskManager(metadata={
                    "max_seq_lengths": [length],
                    "tokenizer": str(tokenizer_path or getattr(tok, "name_or_path", "")),
                })
                lm_eval_kwargs.setdefault("max_length", length)
                result = run_lm_eval(model, tok, tasks=("ruler_vt",), task_manager=manager,
                                     log_samples=True, limit=limit, batch_size=batch_size,
                                     **lm_eval_kwargs)
            except ImportError as exc:
                if "wonderwords" in str(exc) or "nltk" in str(exc):
                    raise ImportError("Install lm-eval[ruler] (wonderwords and nltk)") from exc
                raise
            return dict(vt_rows=extract_ruler_vt_rows(result, seq_length=length, **tags))
        if split not in ("math500_think", "sanity"):
            raise ValueError(f"Unknown lm-eval split: {split}")
        thinking = split == "math500_think"
        if thinking:
            lm_eval_kwargs.setdefault("think_end_token", "</think>")
            max_gen_toks = max_gen_toks or 16384
            lm_eval_kwargs.update(max_gen_toks=max_gen_toks, max_length=max_gen_toks + 4096)
        with (_record_cot_token_counts() if thinking else nullcontext()) as token_counts:
            result = run_lm_eval(
                model, tok, benchmarks=("MATH-500",) if thinking else SANITY_SUITES,
                apply_chat_template=True, enable_thinking=thinking, samples_per_suite=limit or 0,
                batch_size=batch_size, **lm_eval_kwargs,
            )
    if thinking:
        start = spec.shared_eviction_start
        rows = extract_cot_rows(result, tok, eviction_start=start, token_counts=token_counts,
                                **tags)
        return dict(cot_rows=rows, buckets=summarize_cot_buckets(rows, eviction_start=start))
    return dict(sanity_rows=[dict(r, seed=spec.seed)
                             for r in _sanity_rows(result, spec.arm, SANITY_SUITES)])


@torch.inference_mode()
def benchmark_p0_hardware(model, deployments, *, prompt_lengths=(8192, 32768), batch_sizes=(1,),
                          decode_steps=64, repeats=3, vocab_seed=20270104, prefill_chunk=None):
    """Time cached model forwards with identical synthetic inputs across deployments."""
    from .longbench import compact_policy, prefill_compact

    if decode_steps < 1 or repeats < 1:
        raise ValueError("decode_steps and repeats must be positive")
    device = model.device
    cuda = device.type == "cuda"
    vocab = model.config.get_text_config().vocab_size
    rng = torch.Generator(device=device).manual_seed(vocab_seed)

    def timestamp():
        if cuda:
            torch.cuda.synchronize(device)
        return time.perf_counter()

    def measure(ids, positions, spec, nets):
        batch, length = ids.shape
        # Synthetic prompts are unpadded. Patched Qwen attention supplies its own causal mask.
        mask = (dict(full_attention=None, linear_attention=None)
                if spec.model_family == "qwen" and spec.arm != "teacher" else None)
        with compact_policy(model, spec, nets) as states:
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
            start = timestamp()
            output = prefill_compact(model, ids, positions, prefill_chunk=prefill_chunk,
                                     attention_mask=mask)
            prefilled = timestamp()
            for step in range(length, length + decode_steps):
                token = output.logits[:, -1].argmax(-1, keepdim=True)
                output = model(input_ids=token, position_ids=positions[:, step:step + 1],
                               cache=output.cache, attention_mask=mask, use_cache=True,
                               logits_to_keep=1)
            end = timestamp()
            peak = torch.cuda.max_memory_allocated(device) if cuda else 0
            live = torch.cuda.memory_allocated(device) if cuda else 0
            state_bytes = sum(
                stream["state"].nbytes for layer in states.values()
                for stream in ([layer] if batch == 1 else layer.values()) if "state" in stream
            )
        return prefilled - start, (end - prefilled) / decode_steps, peak, live, state_bytes

    rows = []
    for length, batch in product(prompt_lengths, batch_sizes):
        ids = torch.randint(vocab, (batch, length), generator=rng, device=device)
        positions = torch.arange(length + decode_steps, device=device)[None]
        for spec, nets in deployments.items():
            require_frozen_deployment(spec, "hardware")
            measure(ids, positions, spec, nets)  # Warm up before sampling.
            samples = [measure(ids, positions, spec, nets) for _ in range(repeats)]
            prefill, decode, peak, live, state = zip(*samples, strict=True)
            step_time = float(np.median(decode))
            rows.append(dict(arm=spec.arm, seed=spec.seed, prompt_length=length,
                             batch_size=batch, decode_steps=decode_steps, device=str(device),
                             prefill_ms=float(np.median(prefill)) * 1000,
                             decode_ms_per_tok=step_time * 1000, decode_tok_s=batch / step_time,
                             peak_vram_bytes=max(peak), live_vram_bytes=max(live),
                             state_bytes=max(state)))
            if prefill_chunk is not None:
                rows[-1]["prefill_chunk"] = prefill_chunk
    return rows


def load_p0_deployments(model, plan):
    """Load a JSON list of deployment fields plus a checkpoint directory for each fitted arm."""
    cfg = model.config.get_text_config()
    family = "lfm3" if cfg.model_type == "lfm3" else "qwen"
    deployments, costs = {}, []
    locked = set()
    for entry in plan:
        options = dict(entry)
        arm = options.pop("arm")
        if options.pop("model_family", family) != family:
            raise ValueError(f"Deployment does not match {family} teacher")
        directory = options.pop("checkpoint", None)
        needs_ckpt = arm not in ("teacher", "kv384", "kv415")
        nets = {}
        if needs_ckpt:
            if directory is None:
                raise ValueError(f"Supply a checkpoint directory for {arm}")
            path = Path(directory)
            summary = path / "summary.json"
            metadata = json.loads(summary.read_text()) if summary.exists() else {}
            trained = metadata.get("spec", {})
            keys = ("seed", "decoupled_gate", "count_free", "base_slots", *P0_RESCUE_FIELDS)
            if arm in ("rwkv384", "zero_read_384", "kda384"):
                keys += ("mode", "count_mode", "cap")
            for key in keys:
                if key in trained:
                    options.setdefault(key, trained[key])
        spec = P0DeploymentSpec.for_arm(family, arm, **options)
        if (spec.arm, spec.seed) in locked:
            raise ValueError(f"Multiple deployments for {spec.arm} seed {spec.seed}")
        locked.add((spec.arm, spec.seed))
        if needs_ckpt:
            if arm in P0_FIT_ARMS:
                for record in metadata.get("costs", []):
                    costs.append(dict(record, arm=record.get("arm") or arm,
                                      seed=record.get("seed") or spec.seed))
            budget = p0_byte_budget(cfg, rank=spec.rank)
            if (budget["blocks"] * spec.rank != cfg.head_dim
                    or budget["extra_slots"] != P0_EXTRA_SLOTS[spec.rank]
                    or any(key in trained and trained[key] != budget[key]
                           for key in ("blocks", "extra_slots"))):
                raise ValueError(f"Invalid blocks or extra_slots for {arm} rank {spec.rank}")
            rescue = {key: getattr(spec, key) for key in P0_RESCUE_FIELDS}
            for layer in global_attention_layers(model):
                net = MicroHeadDPLR(
                    groups=cfg.num_key_value_heads, heads=cfg.num_attention_heads,
                    width=cfg.head_dim, blocks=budget["blocks"], mode=spec.mode,
                    count_free=spec.count_free, decoupled_gate=spec.decoupled_gate, **rescue,
                )
                net.load_state_dict(load_file(path / f"{layer}.safetensors"))
                nets[layer] = net.eval().requires_grad_(False).to(model.device)
        deployments[spec] = nets
    return deployments, costs


def run_p0_evaluation(args):
    """Run one locked plan across all requested datasets and emit analyze --p0 input."""
    from transformers import AutoTokenizer

    from .longbench import prepare_p0_qa

    model = load_p0_teacher(args.teacher, args.device)
    deployments, costs = load_p0_deployments(model, args.deployments)
    family = next(iter(deployments)).model_family
    if family == "lfm3" and "qa" in args.p0_splits and not args.qwen_tokenizer:
        raise ValueError("Supply --qwen-tokenizer to select the locked LFM3 QA questions")
    tok = AutoTokenizer.from_pretrained(args.teacher)
    documents = []
    docs_128k = None
    for split in args.p0_splits:
        for spec in deployments:
            require_frozen_deployment(spec, split)
        if split in P0_NATURAL_MANIFEST:
            documents.extend(build_p0_natural_split(args.datasets, tok, split, family=family))
        elif split == "128k":
            docs_128k = load_natural_jsonl(args.natural_128k, tok)
            documents.extend(docs_128k)
        elif split == "dev":
            heldout = np.load(args.heldout)
            if family == "qwen":
                verify_p0_fingerprint(family, "heldout_0_16", heldout[:16])
            documents.extend(dict(doc_id=i, split=split, source="heldout", domain="dev",
                                  ids=heldout[i]) for i in P0_DEV_READOUT_INDICES)
    report = evaluate_p0_natural(model, documents, deployments)
    if docs_128k is not None:
        report.setdefault("fingerprints", {})["128k"] = dataset_fingerprint(
            d["ids"] for d in docs_128k
        )
    report.update(deployments=[s.report_fields() for s in deployments], costs=costs, qa_rows=[],
                  id_rows=[], clusters=[], qa_summary=[], id_summary=[])
    if args.read_diagnostics:
        report["read_diagnostics"] = []
        for spec, nets in deployments.items():
            if spec.arm in ("rwkv384", "kda384"):
                report["read_diagnostics"].extend(evaluate_p0_read_interventions(
                    model, heldout[list(P0_DEV_READOUT_INDICES)], spec, nets,
                    doc_ids=P0_DEV_READOUT_INDICES,
                ))
    if "qa" in args.p0_splits:
        qwen = AutoTokenizer.from_pretrained(args.qwen_tokenizer) if family == "lfm3" else tok
        items = prepare_p0_qa(qwen, args.qa_dir, lfm3_tok=tok if family == "lfm3" else None)
        for spec, nets in deployments.items():
            result = evaluate_p0_qa(model, tok, items, spec, nets)
            report["qa_rows"].extend(result.pop("qa_rows"))
            report["qa_summary"].append(dict(arm=spec.arm, seed=spec.seed, **result))
    if "id_64_pairs" in args.p0_splits:
        prompts = paired_lookup_prompts(tok)
        verify_p0_fingerprint(family, "id_64_pairs", (p["prompt"] for p in prompts))
        for spec, nets in deployments.items():
            result = evaluate_p0_id_pairs(model, prompts, spec, nets)
            report["id_rows"].extend(result.pop("id_rows"))
            report["clusters"].extend(result.pop("clusters"))
            report["id_summary"].append(dict(arm=spec.arm, seed=spec.seed, **result))
    if getattr(args, "sanity_source", None):
        report["sanity_rows"] = import_lm_eval_sanity(
            args.sanity_source, args.sanity_converted, arm=args.sanity_arm,
        )
    for split in P0_LM_SPLITS:
        if split not in args.p0_splits or (split == "sanity" and "sanity_rows" in report):
            continue
        for spec, nets in deployments.items():
            result = evaluate_p0_lm_eval(
                model, tok, spec, nets, split=split, tokenizer_path=args.teacher,
                limit=args.lm_eval_limit, max_gen_toks=args.max_cot_gen,
                **({"confirm_run_unsafe_code": args.confirm_run_code} if split == "sanity" else {}),
            )
            if "buckets" in result:
                report.setdefault("cot_summary", []).append(
                    dict(arm=spec.arm, seed=spec.seed, buckets=result.pop("buckets")),
                )
            for key, rows in result.items():
                report.setdefault(key, []).extend(rows)
    if getattr(args, "hardware_bench", False):
        report["hardware_rows"] = benchmark_p0_hardware(
            model, deployments, prompt_lengths=args.hw_lengths, batch_sizes=args.hw_batch_sizes,
            decode_steps=args.hw_decode_steps, repeats=args.hw_repeats,
            prefill_chunk=getattr(args, "hw_prefill_chunk", None),
        )
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", required=True,
        choices=("fit_less", "fit_micro", "fit_kda", "fit_m0", "eval", *P0_FIT_ARMS, "p0_eval"),
    )
    parser.add_argument("--seed", type=int, choices=P0_SEEDS, default=P0_SEEDS[0])
    parser.add_argument("--decoupled-gate", action="store_true")
    parser.add_argument("--count-free", action="store_true")
    parser.add_argument("--deployments", type=json.loads,
                        help='JSON list, e.g. [{"arm":"kv415"},{"arm":"rwkv384",'
                             '"checkpoint":"fit","readout_mode":"linear"}]')
    parser.add_argument("--p0-splits", nargs="+", choices=(
        "dev", *P0_NATURAL_MANIFEST, "qa", "id_64_pairs", "128k", *P0_LM_SPLITS,
    ))
    parser.add_argument("--natural-128k", type=Path)
    parser.add_argument("--lm-eval-limit", type=int)
    parser.add_argument("--max-cot-gen", type=int, default=16384)
    parser.add_argument("--hardware-bench", action="store_true")
    parser.add_argument("--hw-lengths", type=int, nargs="+", default=(8192, 32768))
    parser.add_argument("--hw-batch-sizes", type=int, nargs="+", default=(1,))
    parser.add_argument("--hw-prefill-chunk", type=int)
    parser.add_argument("--hw-decode-steps", type=int, default=64)
    parser.add_argument("--hw-repeats", type=int, default=3)
    parser.add_argument("--sanity-source", type=Path)
    parser.add_argument("--sanity-converted", type=Path)
    parser.add_argument("--sanity-arm", default="rwkv384")
    parser.add_argument("--confirm-run-code", action="store_true",
                        help="Allow lm-eval to execute HumanEval/MBPP code")
    parser.add_argument("--read-diagnostics", action="store_true",
                        help="Replay frozen gates on paired development documents")
    parser.add_argument("--datasets", type=Path)
    parser.add_argument("--qa-dir", type=Path)
    parser.add_argument("--qwen-tokenizer", type=Path)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cached-6layers", type=Path)
    parser.add_argument("--mixed-bin", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("paper/evidence/documents.json"))
    parser.add_argument("--heldout", type=Path)
    parser.add_argument("--long-npy", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--micro-dir", type=Path, default=Path("paper/evidence/grouped/micro-ortho")
    )
    parser.add_argument("--m0-dir", type=Path, default=Path("paper/evidence/grouped/micro-m0"))
    parser.add_argument("--less-dir", type=Path, default=Path("paper/evidence/grouped/less-pos"))
    parser.add_argument("--orig-dir", type=Path, default=Path("paper/evidence/grouped/signed-kl"))
    parser.add_argument(
        "--observations", type=Path, default=Path("paper/evidence/grouped/micro_replication.json")
    )
    parser.add_argument("--out-96", type=Path, default=Path("micro_replication.json"))
    parser.add_argument("--out-32k", type=Path, default=Path("micro_long32k.json"))
    parser.add_argument("--run-96", action="store_true")
    parser.add_argument("--run-32k", action="store_true")
    args = parser.parse_args()
    if args.stage == "p0_eval":
        if args.p0_splits is None:
            args.p0_splits = [] if args.hardware_bench or args.sanity_source else ["dev"]
        if not args.deployments or not args.out:
            parser.error("P0 evaluation requires --deployments and --out")
        if bool(args.sanity_source) != bool(args.sanity_converted):
            parser.error("Supply --sanity-source and --sanity-converted together")
        if "sanity" in args.p0_splits and not (args.sanity_source or args.confirm_run_code):
            parser.error("HumanEval and MBPP require --confirm-run-code and HF_ALLOW_CODE_EVAL=1")
        if "128k" in args.p0_splits and not args.natural_128k:
            parser.error("Supply --natural-128k for the 128k split")
        if args.read_diagnostics and "dev" not in args.p0_splits:
            parser.error("--read-diagnostics requires dev in --p0-splits")
        if "dev" in args.p0_splits and not args.heldout:
            parser.error("Supply --heldout for readout development")
        if set(args.p0_splits).intersection(P0_NATURAL_MANIFEST) and not args.datasets:
            parser.error("Supply --datasets for natural splits")
        if "qa" in args.p0_splits and not args.qa_dir:
            parser.error("Supply --qa-dir for QA")
        run_p0_evaluation(args)
        return
    if args.stage != "eval":
        if not (args.out and args.mixed_bin and args.heldout):
            parser.error("Fitting requires --out, --mixed-bin and --heldout.")
        fit_and_align(args)
        return
    if not (args.run_96 or args.run_32k):
        parser.error("Choose --run-96 or --run-32k.")
    if (args.run_96 and not args.heldout) or (args.run_32k and not args.long_npy):
        parser.error("Supply --heldout for --run-96 and --long-npy for --run-32k.")
    eval_96_and_32k(args)


if __name__ == "__main__":
    main()
