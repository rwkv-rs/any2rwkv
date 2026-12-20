"""Supplemental Qwen3.5 evaluation and static decode cache measurements.

On an unmasked eight-GPU host the default assignments are 0-3, 4 and 5-7:

  timeout 24h .venv/bin/python -m paper.experiments.run_supplemental_suite --task 64k --gpus 4
  timeout 24h .venv/bin/python -m paper.experiments.run_supplemental_suite --task systems --gpus 1
  timeout 24h .venv/bin/python -m paper.experiments.run_supplemental_suite --task mass --gpus 3

Set CUDA_VISIBLE_DEVICES to choose a different assignment.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoTokenizer

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from any2rwkv.tmix.micro_dplr import MicroHeadDPLR
from paper.experiments import run_2b_fp16_suite as fp16
from paper.experiments.check_read import load_teacher
from paper.experiments.group_data import evictions, projections, retain
from paper.experiments.interventions import dense_far
from paper.experiments.sample import records
from paper.experiments.study import cache_bytes, divergences

PAPER = Path(__file__).resolve().parents[1]
SEED, DRAWS = fp16.SEED, fp16.DRAWS
SINKS, WINDOW, SLOTS = 4, 1024, 384
START = SINKS + WINDOW + SLOTS
LENGTH = 65_536
SEGMENTS = {**fp16.SEGMENTS, "32-64K": (32768, LENGTH)}
RAW, CAP = "micro-ortho", "micro-ortho-clamp"
MODES = {
    "64k": ("keep-384", "keep-415", RAW, CAP),
    "mass": ("keep-384", "learned_gate", "exact_mass_m", "exact_content_F"),
}
PAIRS = {
    "64k": ((CAP, "keep-415"), (CAP, RAW), (RAW, "keep-415"), (CAP, "keep-384")),
    "mass": (("exact_mass_m", "learned_gate"), ("exact_content_F", "learned_gate"),
             ("learned_gate", "keep-384")),
}
OUTPUTS = {
    "64k": "v2_2b_64k_fp16.json",
    "systems": "v2_systems_concurrency.json",
    "mass": "v2_2b_mass_control.json",
    "mechanism": "v2_2b_mechanism_64k.json",
    "adaptive": "v2_2b_adaptive_cal.json",
    "diag_ablation": "v2_2b_diag_ablation.json",
}
DEVICES = {
    "64k": (0, 1, 2, 3), "systems": (4,), "mass": (5, 6, 7),
    "mechanism": tuple(range(8)),
    "adaptive": (0, 1, 2, 3),
    "diag_ablation": (0, 1, 2, 3),
}


def papers(args):
    heldout = json.loads((args.data_dir / "heldout.json").read_text())
    long_docs = json.loads((args.data_dir / "long.json").read_text())
    if len(long_docs) < 6:
        raise ValueError("Expected six development rows in long.json")
    exclude = {r["row"] for r in heldout + long_docs[:6]}
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    docs = []
    seen = set()
    for row, record in enumerate(records(args.parquet, ["category", "untruncated_content"])):
        category, text = record["category"], record["untruncated_content"]
        if row in exclude or not (category or "").startswith("arxiv_") or not text:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) < LENGTH:
            continue
        tokens = np.asarray(ids[:LENGTH], dtype="<u4")
        digest = hashlib.sha256(tokens).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        meta = dict(index=len(docs), source=category, row=row, category=category,
                    digest=digest, orig_tokens=len(ids))
        docs.append((meta, tokens))
        print(f"Selected 64K paper {len(docs)} from row {row} ({len(ids)} tokens)", flush=True)
        if len(docs) == 16:
            break
    if not docs:
        raise ValueError(f"No eligible 64K papers in {args.parquet}")
    if len(docs) < 12:
        print(f"Found {len(docs)} eligible papers, below target 12. Using all.", flush=True)
    return docs


def heldout_documents(data_dir):
    meta = json.loads((data_dir / "heldout.json").read_text())
    data = np.load(data_dir / "heldout.npy", mmap_mode="r")
    if data.shape != (len(meta), 8192) or len(meta) < 64:
        raise ValueError(f"Unexpected heldout shape {data.shape} or metadata count {len(meta)}")
    if sum(r["source"] == "math" for r in meta[32:64]) != 16:
        raise ValueError("Expected 16 math and 16 papers/code documents in heldout[32:64]")
    docs = []
    for i in range(32, 64):
        tokens = np.asarray(data[i], dtype="<u4")
        if hashlib.sha256(tokens).hexdigest() != meta[i]["digest"]:
            raise ValueError(f"Token digest mismatch for heldout[{i}]")
        docs.append((dict(index=i, **meta[i]), tokens))
    return docs


def load_micro(directory, config, device, *, mode="ortho_dplr"):
    nets = {}
    for i, kind in enumerate(config.layer_types):
        if kind == "full_attention":
            net = MicroHeadDPLR(groups=config.num_key_value_heads, heads=config.num_attention_heads,
                                width=config.head_dim, mode=mode, gamma_cap=1.0)
            net.load_state_dict(load_file(directory / f"{i}.safetensors"))
            nets[RAW, i] = net.requires_grad_(False).eval().to(device)
    return nets


def custom_forward(model, nets, tokens, *, slots=SLOTS, caps=None, count_mode="raw",
                   gate_scales=None):
    """Run 2B model with flexible per-layer cap, count_mode (raw/neff_*), and gate_scale."""
    neff_means = {}

    def make_attn(layer, net, layer_idx):
        def fwd(*, hidden_states, position_embeddings, **kwargs):
            q, k, v, gate = projections(layer, hidden_states, position_embeddings)
            local, logz, trace, _, start = retain(q, k, v, slots, WINDOW, SINKS)
            if net is not None:
                key, value = evictions(k, v, trace, start)
                query, z, retained = q[0, start:], logz[0, start:], local[0, start:]
                cap = None if caps is None else caps.get(layer_idx, caps.get("default"))
                gs = 1.0 if gate_scales is None else gate_scales.get(layer_idx, 1.0)
                if count_mode != "raw":
                    eff_orig = net.effective_gates

                    def record_counts(q_in, z_in, counts_in, read_in, loc_in):
                        g_out = eff_orig(q_in, z_in, counts_in, read_in, loc_in)
                        neff_means[str(layer_idx)] = dict(
                            n_eff_mean=float(counts_in.float().mean().item()),
                            n_eff_tail=float(counts_in[-4096:].float().mean().item()),
                            gate_mean=float((g_out * gs).mean().item()),
                            gate_tail=float((g_out[-4096:] * gs).mean().item()),
                        )
                        return g_out

                    with patch.object(net, "effective_gates", record_counts):
                        tail, state = net.sequential_blend(
                            key, value, query, z, retained, state_dtype=torch.float16,
                            clamp_counts=cap, count_mode=count_mode, gate_scale=gs,
                        )
                else:
                    tail, state = net.sequential_blend(
                        key, value, query, z, retained, state_dtype=torch.float16,
                        clamp_counts=cap, count_mode="raw", gate_scale=gs,
                    )
                assert state.dtype == torch.float16 and state.nbytes == 65_536
                assert torch.isfinite(state).all().item() and torch.isfinite(tail).all().item()
                local[0, start:] = tail
            return layer.o_proj((local * gate.float()).flatten(2).to(hidden_states)), None
        return fwd

    with ExitStack() as stack:
        for i in fp16.ALL_LAYERS:
            layer = model.model.layers[i].self_attn
            net = None if nets is None else nets[RAW, i]
            stack.enter_context(patch.object(layer, "forward", make_attn(layer, net, i)))
        hidden = model.model(input_ids=tokens, use_cache=False).last_hidden_state
    return hidden, neff_means


def score_hidden(model, teacher_hidden, student_hidden, tokens, segs):
    labels = tokens.roll(-1, dims=1)
    chunks = []
    for s0 in range(0, tokens.size(1), 512):
        sl = slice(s0, s0 + 512)
        y = labels[0, sl, None]
        logp = model.lm_head(teacher_hidden[0, sl]).float().log_softmax(-1)
        prob = logp.exp()
        t_nll = -logp.gather(-1, y).squeeze(-1)
        logq = model.lm_head(student_hidden[0, sl]).float().log_softmax(-1)
        kl = ((logp - logq) * prob).sum(-1)
        nll = -logq.gather(-1, y).squeeze(-1)
        chunks.append(torch.stack((kl, nll, t_nll)))
        del logp, prob, logq
    kl, nll, t_nll = torch.cat(chunks, dim=1).double().cpu()
    return dict(
        kl=kl.mean().item(),
        nll=nll[:-1].mean().item(),
        teacher_nll=t_nll[:-1].mean().item(),
        seg_kls={k: kl[a:b].mean().item() for k, (a, b) in segs.items()},
    )


def summarize_flexible(rows, modes, pairs, segs):
    draws = {}
    indices = sorted({r["index"] for r in rows})
    by_key = {(r["index"], r["mode"]): r for r in rows}

    def block(seg=None):
        vals, means, paired = {}, {}, {}
        metrics = ("kl",) if seg else ("kl", "nll")
        for m in modes:
            means[m] = {}
            for met in metrics:
                arr = np.array([by_key[i, m]["seg_kls"][seg] if seg else by_key[i, m][met]
                                for i in indices], dtype=float)
                vals[m, met] = arr
                means[m][met] = fp16.bootstrap(arr, draws)
        for a, b in pairs:
            p = {}
            for met in metrics:
                d = vals[a, met] - vals[b, met]
                p[met] = dict(**fp16.bootstrap(d, draws), wins=int((d < 0).sum()),
                              losses=int((d > 0).sum()), ties=int((d == 0).sum()))
            paired.setdefault(a, {})[b] = p
        return dict(n=len(indices), means=means, paired=paired)

    return dict(full=block(), segments={s: block(s) for s in segs})


def load_long32k_docs(data_dir, idx_range):
    arr = np.load(data_dir / "long.npy", mmap_mode="r")
    meta = json.loads((data_dir / "long.json").read_text())
    return [(dict(index=i, **meta[i]), np.asarray(arr[i], dtype="<u4")) for i in idx_range]


@torch.no_grad()
def _eval_configs_worker(rank, devices, model_path, ckpt_paths, docs, configs, segs, shards):
    device = torch.device("cuda", devices[rank])
    torch.cuda.set_device(device)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = load_teacher(model_path, device).requires_grad_(False).eval()
    cfg = model.config.get_text_config()
    loaded = {k: load_micro(p, cfg, device, mode=m) for k, (p, m) in ckpt_paths.items()}
    rows = []
    for meta, ids in docs[rank::len(devices)]:
        tokens = torch.tensor(ids.astype(np.int64)[None], device=device)
        teacher_h = model.model(input_ids=tokens, use_cache=False).last_hidden_state
        for name, spec in configs.items():
            nets = loaded[spec["ckpt"]] if spec.get("ckpt") else None
            stu_h, neff = custom_forward(
                model, nets, tokens,
                slots=spec.get("slots", SLOTS),
                caps=spec.get("caps"),
                count_mode=spec.get("count_mode", "raw"),
                gate_scales=spec.get("gate_scales"),
            )
            sc = score_hidden(model, teacher_h, stu_h, tokens, segs)
            del stu_h
            row = dict(**meta, mode=name, **sc)
            if neff:
                row["neff_diag"] = neff
            rows.append(row)
        del teacher_h
        torch.cuda.empty_cache()
        print(f"[rank {rank}] doc {meta['index']} done ({len(configs)} modes)", flush=True)
    shards[rank] = rows


def run_parallel_configs(devices, model_path, ckpt_paths, docs, configs, segs):
    n = min(len(devices), len(docs))
    with mp.get_context("spawn").Manager() as mgr:
        shards = mgr.dict()
        mp.spawn(_eval_configs_worker,
                 args=(devices[:n], model_path, ckpt_paths, docs, configs, segs, shards),
                 nprocs=n)
        return [r for rank in range(n) for r in shards[rank]]


def run_adaptive_study(args):
    """Strict dev/test adaptive calibration study on 2B (32K dev -> 32K & 64K blind test)."""
    ckpts = {"ortho": (args.ckpt_dir / RAW, "ortho_dplr")}
    dev_docs = load_long32k_docs(args.data_dir, range(6))
    test32_docs = load_long32k_docs(args.data_dir, range(6, 24))
    test64_docs = papers(args)

    # Phase 1: Dev sweep on 6 dev 32K papers (disjoint from all 18 32K and 16 64K test papers)
    dev_cfgs = {
        "keep-415": dict(slots=415),
        "raw": dict(ckpt="ortho"),
        "cap": dict(ckpt="ortho", caps={"default": fp16.CAP}),
        "neff_unit": dict(ckpt="ortho", count_mode="neff_unit"),
        "neff_unit_gm": dict(ckpt="ortho", count_mode="neff_unit_groupmean"),
        "neff_eta": dict(ckpt="ortho", count_mode="neff_eta"),
        "cap_l23_0.0": dict(ckpt="ortho", caps={"default": fp16.CAP}, gate_scales={23: 0.0}),
        "cap_l23_0.25": dict(ckpt="ortho", caps={"default": fp16.CAP}, gate_scales={23: 0.25}),
        "cap_l23_0.5": dict(ckpt="ortho", caps={"default": fp16.CAP}, gate_scales={23: 0.5}),
        "cap_l23_0.75": dict(ckpt="ortho", caps={"default": fp16.CAP}, gate_scales={23: 0.75}),
    }
    print("=== Adaptive Phase 1a: Dev sweep (6 dev 32K papers) ===", flush=True)
    dev_rows = run_parallel_configs(args.devices, args.model, ckpts, dev_docs, dev_cfgs,
                                    fp16.SEGMENTS)
    dev_means = {m: float(np.mean([r["kl"] for r in dev_rows if r["mode"] == m]))
                 for m in dev_cfgs}
    print("Dev KL means:", {k: round(v, 5) for k, v in dev_means.items()}, flush=True)
    alpha_cands = [(0.0, "cap_l23_0.0"), (0.25, "cap_l23_0.25"),
                   (0.5, "cap_l23_0.5"), (0.75, "cap_l23_0.75"), (1.0, "cap")]
    best_alpha, _ = min(alpha_cands, key=lambda x: dev_means[x[1]])
    print(f"Dev-selected last-layer scale alpha = {best_alpha}", flush=True)

    # Phase 1b: Greedy layer-wise cap coordinate sweep on the 6 dev 32K papers
    print("=== Adaptive Phase 1b: Dev layer-wise cap coordinate sweep ===", flush=True)
    layer_caps = {i: fp16.CAP for i in fp16.ALL_LAYERS}
    best_kl = dev_means["cap"]
    sweep_trace = []
    for layer_idx in (23, 3, 19, 7, 15, 11):
        cand_cfgs = {}
        for val in (1500, 3000, 6780, 12000, None):
            if val == layer_caps[layer_idx]:
                continue
            trial = dict(layer_caps)
            trial[layer_idx] = val
            cand_cfgs[f"l{layer_idx}_{val}"] = dict(ckpt="ortho", caps=trial)
        cand_rows = run_parallel_configs(args.devices, args.model, ckpts, dev_docs, cand_cfgs,
                                         fp16.SEGMENTS)
        cand_scores = {m: float(np.mean([r["kl"] for r in cand_rows if r["mode"] == m]))
                       for m in cand_cfgs}
        best_m, best_v = min(cand_scores.items(), key=lambda x: x[1])
        chosen = layer_caps[layer_idx]
        if best_v < best_kl - 1e-6:
            raw_v = best_m.split("_", 1)[1]
            chosen = None if raw_v == "None" else int(raw_v)
            layer_caps[layer_idx] = chosen
            best_kl = best_v
        sweep_trace.append(dict(layer=layer_idx, chosen_cap=chosen, dev_kl=best_kl,
                                candidates=cand_scores))
        print(f"  Layer {layer_idx}: chosen={chosen}, dev_kl={best_kl:.5f}", flush=True)

    # Phase 2: Blind held-out evaluation on 18 32K papers & 16 64K papers
    test_cfgs = {
        "keep-415": dict(slots=415),
        "raw": dict(ckpt="ortho"),
        "cap": dict(ckpt="ortho", caps={"default": fp16.CAP}),
        "neff_unit": dict(ckpt="ortho", count_mode="neff_unit"),
        "neff_unit_gm": dict(ckpt="ortho", count_mode="neff_unit_groupmean"),
        "neff_eta": dict(ckpt="ortho", count_mode="neff_eta"),
        "cap_l23": dict(ckpt="ortho", caps={"default": fp16.CAP}, gate_scales={23: best_alpha}),
        "layer_cap": dict(ckpt="ortho", caps=layer_caps),
    }
    modes = list(test_cfgs.keys())
    pairs = [(m, "keep-415") for m in modes if m != "keep-415"] + [
        (m, "cap") for m in modes if m not in ("keep-415", "cap")
    ]
    print("=== Adaptive Phase 2a: Blind 32K test (18 papers) ===", flush=True)
    rows32 = run_parallel_configs(args.devices, args.model, ckpts, test32_docs, test_cfgs,
                                  fp16.SEGMENTS)
    print("=== Adaptive Phase 2b: Blind 64K test (16 papers) ===", flush=True)
    rows64 = run_parallel_configs(args.devices, args.model, ckpts, test64_docs, test_cfgs,
                                  SEGMENTS)
    return dict(
        task="adaptive", model=args.model.name, seed=SEED,
        dev_docs=[m["index"] for m, _ in dev_docs],
        dev_means=dev_means, dev_selected_alpha=best_alpha,
        dev_selected_layer_caps={str(k): v for k, v in layer_caps.items()},
        dev_sweep_trace=sweep_trace,
        test32=dict(rows=rows32, summary=summarize_flexible(rows32, modes, pairs, fp16.SEGMENTS)),
        test64=dict(rows=rows64, summary=summarize_flexible(rows64, modes, pairs, SEGMENTS)),
    )


def run_diag_ablation(args):
    """Fair end-to-end 32K & 64K comparison of Diagonal-only (KDA) vs Orthogonal-erase DPLR."""
    kda_dir = args.ckpt_dir / "micro-kda"
    if not (kda_dir / "3.safetensors").exists():
        raise FileNotFoundError(f"Missing micro-kda checkpoints in {kda_dir}")
    ckpts = {
        "ortho": (args.ckpt_dir / RAW, "ortho_dplr"),
        "kda": (kda_dir, "kda"),
    }
    cfgs = {
        "keep-384": dict(slots=384),
        "keep-415": dict(slots=415),
        "kda-raw": dict(ckpt="kda"),
        "kda-cap": dict(ckpt="kda", caps={"default": fp16.CAP}),
        "ortho-raw": dict(ckpt="ortho"),
        "ortho-cap": dict(ckpt="ortho", caps={"default": fp16.CAP}),
    }
    modes = list(cfgs.keys())
    pairs = [
        ("ortho-cap", "kda-cap"), ("ortho-raw", "kda-raw"),
        ("kda-cap", "keep-415"), ("ortho-cap", "keep-415"),
        ("kda-cap", "kda-raw"), ("ortho-cap", "ortho-raw"),
    ]
    test32_docs = load_long32k_docs(args.data_dir, range(6, 24))
    test64_docs = papers(args)
    print("=== Diag Ablation: 32K (18 held-out papers) ===", flush=True)
    rows32 = run_parallel_configs(args.devices, args.model, ckpts, test32_docs, cfgs, fp16.SEGMENTS)
    print("=== Diag Ablation: 64K (16 papers) ===", flush=True)
    rows64 = run_parallel_configs(args.devices, args.model, ckpts, test64_docs, cfgs, SEGMENTS)
    return dict(
        task="diag_ablation", model=args.model.name, seed=SEED, clamp_counts=fp16.CAP,
        test32=dict(rows=rows32, summary=summarize_flexible(rows32, modes, pairs, fp16.SEGMENTS)),
        test64=dict(rows=rows64, summary=summarize_flexible(rows64, modes, pairs, SEGMENTS)),
    )


def mass_attention(layer, net, mode, *, hidden_states, position_embeddings, **kwargs):
    q, k, v, output_gate = projections(layer, hidden_states, position_embeddings)
    local, logz, trace, geometry, start = retain(q, k, v, SLOTS, WINDOW, SINKS)
    key, value = evictions(k, v, trace, start)
    query, z, retained = q[0, start:], logz[0, start:], local[0, start:]
    positions = torch.arange(start, q.size(1), device=q.device)
    info = SimpleNamespace(log_z=logz, trace=trace)
    mass, far = dense_far(geometry, (None, None, None, q, k, v, info), positions)
    effective = net.effective_gates

    def substitute(query, z, counts, read, local_blocks):
        if mode == "exact_mass_m":
            # A single dense mass per query head broadcasts over its four value blocks.
            return mass[0, ..., None]
        assert mode == "exact_content_F"
        # Reliability depends on the rounded read. Evaluate it before substituting F
        # in the transient read buffer used by sequential_blend's final interpolation.
        gate = effective(query, z, counts, read, local_blocks)
        read.copy_(far[0].view_as(read))
        return gate

    with patch.object(net, "effective_gates", substitute):
        tail, state = net.sequential_blend(key, value, query, z, retained,
                                           state_dtype=torch.float16)
    assert state.dtype == torch.float16 and state.nbytes == 65_536
    if not torch.isfinite(tail).all().item() or not torch.isfinite(state).all().item():
        raise FloatingPointError(f"Nonfinite {mode} at layer {layer.layer_idx}")
    local[0, start:] = tail
    return layer.o_proj((local * output_gate.float()).flatten(2).to(hidden_states)), None


def policy_forward(model, nets, tokens, task, mode):
    if task == "64k":
        # Extend both the suite's effective-gate and per-write FP16 observers. Each
        # GPU worker runs one document at a time, with absolute query coordinates.
        with patch.dict(fp16.SEGMENTS, SEGMENTS):
            output, stats = fp16.policy_forward(model, nets, tokens, mode, long=True)
        if mode in (RAW, CAP):
            assert stats["state_bytes"] == 65_536
        return output, stats

    if mode in ("keep-384", "learned_gate"):
        name = RAW if mode == "learned_gate" else mode
        output, stats = fp16.policy_forward(model, nets, tokens, name)
        if output is None:
            raise FloatingPointError(f"Nonfinite {mode} at layer {stats['first_nonfinite_layer']}")
        return output, dict(state_bytes=stats["state_bytes"])
    with ExitStack() as stack:
        for i in fp16.ALL_LAYERS:
            layer = model.model.layers[i].self_attn
            forward = partial(mass_attention, layer, nets[RAW, i], mode)
            stack.enter_context(patch.object(layer, "forward", forward))
        output = model.model(input_ids=tokens, use_cache=False).last_hidden_state
    return output, dict(state_bytes=65_536)


def segment_kls(blocks):
    assert len(blocks) == 16
    return {name: float(np.mean(blocks[a // 4096:b // 4096]))
            for name, (a, b) in SEGMENTS.items()}


MECH_KEYS = (
    "true_mass_m", "oracle_g_star", "oracle_g_star_head", "learned_g_raw", "capped_g_cap",
    "abs_err_raw", "abs_err_cap", "cos_align", "mse_zero", "mse_raw", "mse_cap", "mse_star",
)


def measure_layer_mechanism(layer, net, hidden_states, position_embeddings):
    q, k, v, _ = projections(layer, hidden_states, position_embeddings)
    local, logz, trace, geometry, start = retain(q, k, v, SLOTS, WINDOW, SINKS)
    key, value = evictions(k, v, trace, start)
    query, z, retained = q[0, start:], logz[0, start:], local[0, start:]
    effective = net.effective_gates
    captured = {}

    def capture(q_in, z_in, counts, read, local_blocks):
        g_raw = effective(q_in, z_in, counts, read, local_blocks)
        g_cap = effective(q_in, z_in, counts.clamp(max=fp16.CAP), read, local_blocks)
        captured["read"] = read.detach().clone()
        captured["local_blocks"] = local_blocks.detach().clone()
        captured["g_raw"] = g_raw.detach().clone()
        captured["g_cap"] = g_cap.detach().clone()
        return g_raw

    with patch.object(net, "effective_gates", capture):
        _, state = net.sequential_blend(key, value, query, z, retained, state_dtype=torch.float16)
    assert state.dtype == torch.float16 and state.nbytes == 65_536
    assert torch.isfinite(state).all().item()
    read_all = captured["read"].float()
    local_all = captured["local_blocks"].float()
    g_raw_all = captured["g_raw"].float()
    g_cap_all = captured["g_cap"].float()
    captured.clear()
    del key, value, query, z, retained, state

    info = SimpleNamespace(log_z=logz, trace=trace)
    data = (None, None, None, q, k, v, info)
    out = {}
    for seg_name, (lo, hi) in SEGMENTS.items():
        seg_lo = max(lo, start)
        if seg_lo >= hi:
            continue
        totals = dict.fromkeys(MECH_KEYS, 0.0)
        count = 0
        positions = torch.arange(seg_lo, hi, device=q.device)
        for pos in positions.split(256):
            idx = pos - start
            mass, far = dense_far(geometry, data, pos)
            m = mass[0].float()  # [B, H]
            far_b = far[0].float().unflatten(-1, (4, 64))  # [B, H, 4, 64]
            loc_b = local_all[idx]
            read_b = read_all[idx]
            g_r = g_raw_all[idx]
            g_c = g_cap_all[idx]
            diff_f = far_b - loc_b
            r = m[..., None, None] * diff_f  # exact Y* - L
            dR = read_b - loc_b
            dot = (r * dR).sum(dim=-1)
            denom = (dR * dR).sum(dim=-1)
            g_star = torch.where(denom > 1e-12, (dot / denom.clamp_min(1e-12)).clamp(0.0, 1.0),
                                 torch.zeros_like(dot))
            dot_h = dot.sum(dim=-1)
            denom_h = denom.sum(dim=-1)
            g_star_h = torch.where(denom_h > 1e-12,
                                   (dot_h / denom_h.clamp_min(1e-12)).clamp(0.0, 1.0),
                                   torch.zeros_like(dot_h))
            # Cosine similarity between F - L and R - L per block
            f_norm = diff_f.norm(dim=-1).clamp_min(1e-12)
            r_norm = dR.norm(dim=-1).clamp_min(1e-12)
            cos_sim = ((diff_f * dR).sum(dim=-1) / (f_norm * r_norm)).clamp(-1.0, 1.0)

            mse_zero = r.square().sum(dim=-1)
            mse_raw = (r - g_r[..., None] * dR).square().sum(dim=-1)
            mse_cap = (r - g_c[..., None] * dR).square().sum(dim=-1)
            mse_star = (r - g_star[..., None] * dR).square().sum(dim=-1)

            n_el = g_star.numel()
            count += n_el
            totals["true_mass_m"] += m.sum().item() * 4.0
            totals["oracle_g_star"] += g_star.sum().item()
            totals["oracle_g_star_head"] += g_star_h.sum().item() * 4.0
            totals["learned_g_raw"] += g_r.sum().item()
            totals["capped_g_cap"] += g_c.sum().item()
            totals["abs_err_raw"] += (g_r - g_star).abs().sum().item()
            totals["abs_err_cap"] += (g_c - g_star).abs().sum().item()
            totals["cos_align"] += cos_sim.sum().item()
            totals["mse_zero"] += mse_zero.sum().item()
            totals["mse_raw"] += mse_raw.sum().item()
            totals["mse_cap"] += mse_cap.sum().item()
            totals["mse_star"] += mse_star.sum().item()
        row = {k: totals[k] / count for k in MECH_KEYS}
        row["tokens"] = hi - seg_lo
        row["nmse_raw"] = totals["mse_raw"] / max(totals["mse_zero"], 1e-12)
        row["nmse_cap"] = totals["mse_cap"] / max(totals["mse_zero"], 1e-12)
        row["nmse_star"] = totals["mse_star"] / max(totals["mse_zero"], 1e-12)
        out[seg_name] = row
    del read_all, local_all, g_raw_all, g_cap_all, local, logz, trace
    return out


def evaluate_mechanism_document(model, nets, tokens, meta):
    layer_stats = {}

    def make_hook(idx, orig_forward):
        def wrapped(*, hidden_states, position_embeddings, **kwargs):
            layer_stats[str(idx)] = measure_layer_mechanism(
                model.model.layers[idx].self_attn, nets[RAW, idx],
                hidden_states, position_embeddings,
            )
            return orig_forward(hidden_states=hidden_states,
                                position_embeddings=position_embeddings, **kwargs)
        return wrapped

    with ExitStack() as stack:
        for i in fp16.ALL_LAYERS:
            attn = model.model.layers[i].self_attn
            stack.enter_context(patch.object(attn, "forward", make_hook(i, attn.forward)))
        model.model(input_ids=tokens, use_cache=False)
    torch.cuda.empty_cache()
    return [dict(**meta, layers=layer_stats)]


def mechanism_result(docs, rows):
    rows.sort(key=lambda r: r["index"])
    assert len(rows) == len(docs)
    draws = {}
    segments = {}
    for seg in SEGMENTS:
        seg_summary = {}
        for key in (*MECH_KEYS, "nmse_raw", "nmse_cap", "nmse_star"):
            if key.startswith("mse_"):
                continue
            per_doc = np.array([
                np.mean([r["layers"][str(i)][seg][key] for i in fp16.ALL_LAYERS])
                for r in rows
            ], dtype=float)
            seg_summary[key] = fp16.bootstrap(per_doc, draws)
        # Pooled NMSE across layers per document (exact ratio of summed MSEs)
        for tag in ("raw", "cap", "star"):
            per_doc_nmse = np.array([
                sum(r["layers"][str(i)][seg][f"mse_{tag}"] for i in fp16.ALL_LAYERS) /
                max(sum(r["layers"][str(i)][seg]["mse_zero"] for i in fp16.ALL_LAYERS), 1e-12)
                for r in rows
            ], dtype=float)
            seg_summary[f"pooled_nmse_{tag}"] = fp16.bootstrap(per_doc_nmse, draws)
        # Per-layer means
        per_layer = {}
        for i in fp16.ALL_LAYERS:
            per_layer[str(i)] = {
                key: float(np.mean([r["layers"][str(i)][seg][key] for r in rows]))
                for key in ("true_mass_m", "oracle_g_star", "learned_g_raw",
                            "capped_g_cap", "cos_align", "nmse_raw", "nmse_cap", "nmse_star")
            }
        seg_summary["per_layer"] = per_layer
        segments[seg] = seg_summary
    return dict(
        task="mechanism", seed=SEED, gamma_cap=1.0, state_dtype="float16",
        sinks=SINKS, window=WINDOW, slots=SLOTS, clamp_counts=fp16.CAP,
        n_docs=len(rows), layers=list(fp16.ALL_LAYERS),
        measurement=(
            "Exact teacher attention mass m, Proposition 2 optimal gate g* = "
            "clip_[0,1](<Y*-L, R-L>/||R-L||^2), uncapped learned gate g, and capped gate "
            "g_cap evaluated on exact teacher layer activations with genuine sequential "
            "FP16 Blockwise RWKV-7 states across all post-eviction tokens of 16 64K papers."
        ),
        bootstrap=dict(draws=DRAWS, seed=SEED, unit="document", interval="percentile 95%"),
        segments=segments,
        rows=rows,
    )


def evaluate_document(model, nets, tokens, task, meta):
    logits = {}

    def teacher_head(block):
        # divergences projects 512-token views and returns 4096-token KL means.
        offset = block.storage_offset()
        if offset not in logits:
            logits[offset] = model.lm_head(block)
            assert logits[offset].dtype == torch.bfloat16
        return logits[offset]

    teacher = SimpleNamespace(lm_head=teacher_head)
    rows = []
    try:
        hidden = model.model(input_ids=tokens, use_cache=False).last_hidden_state
        labels = tokens.roll(-1, dims=1)
        for mode in MODES[task]:
            target, stats = policy_forward(model, nets, tokens, task, mode)
            if target is None:
                scores = dict(kl=None, nll=None, prefix=None, tail=None,
                              teacher_nll=rows[0]["teacher_nll"],
                              seg_kls=dict.fromkeys(SEGMENTS))
            else:
                scores = divergences(teacher, model, hidden, target, labels)
                del target
                if rows:
                    assert scores["teacher_nll"] == rows[0]["teacher_nll"]
                blocks = scores.pop("segments")
                if task == "64k":
                    scores["seg_kls"] = segment_kls(blocks)
                if not all(math.isfinite(scores[k]) for k in ("kl", "nll", "teacher_nll")):
                    raise FloatingPointError(f"Nonfinite scores for {meta['index']=}, {mode=}")
            rows.append(dict(**meta, mode=mode, **scores, **stats))
        del hidden
        return rows
    finally:
        logits.clear()
        torch.cuda.empty_cache()


def score_summary(task, scores, indices, draws, segment=None):
    metrics = ("kl",) if segment else ("kl", "nll", "teacher_nll", "prefix", "tail")
    values, means, paired = {}, {}, {}
    for mode in MODES[task]:
        sample = [scores[i, mode] for i in indices]
        means[mode] = {}
        for metric in metrics:
            x = np.array([r["seg_kls"][segment] if segment else r[metric] for r in sample],
                         dtype=float)
            values[mode, metric] = x
            means[mode][metric] = fp16.bootstrap(x, draws)
    for mode, control in PAIRS[task]:
        pair = {}
        for metric in ("kl",) if segment else ("kl", "nll"):
            diff = values[mode, metric] - values[control, metric]
            pair[metric] = dict(**fp16.bootstrap(diff, draws), wins=int((diff < 0).sum()),
                                losses=int((diff > 0).sum()), ties=int((diff == 0).sum()))
        paired.setdefault(mode, {})[control] = pair
    return dict(n=len(indices), means=means, paired=paired)


def document_result(task, docs, rows):
    order = MODES[task]
    rows.sort(key=lambda r: (r["index"], order.index(r["mode"])))
    indices = [meta["index"] for meta, _ in docs]
    scores = {(r["index"], r["mode"]): r for r in rows}
    assert len(scores) == len(rows) == len(indices) * len(order)
    draws = {}
    groups = dict(all=indices)
    if task == "mass":
        groups["math"] = [i for i in indices if scores[i, "keep-384"]["source"] == "math"]
        groups["other"] = [i for i in indices if scores[i, "keep-384"]["source"] != "math"]
    summary = {name: dict(full=score_summary(task, scores, ids, draws))
               for name, ids in groups.items()}
    result = dict(task=task, seed=SEED, gamma_cap=1.0, state_dtype="float16",
                  sinks=SINKS, window=WINDOW, slots=SLOTS, rows=rows, summary=summary,
                  bootstrap=dict(draws=DRAWS, seed=SEED, unit="document",
                                 difference="mode minus control", interval="percentile 95%"))
    if task == "64k":
        result["clamp_counts"] = fp16.CAP
        result["trajectory_measurement"] = (
            "Post-eviction queries by absolute position. Per-layer means over heads and "
            "blocks, maximum absolute finite FP16 write and count of nonfinite elements."
        )
        group = summary["all"]
        group["segments"] = {s: score_summary(task, scores, indices, draws, s) for s in SEGMENTS}
        with patch.dict(fp16.SEGMENTS, SEGMENTS):
            group["trajectory"] = fp16.trajectory_summary(scores, indices)
        group["state"] = {}
        for mode in (RAW, CAP):
            sample = [scores[i, mode] for i in indices]
            group["state"][mode] = dict(state_bytes=sample[0]["state_bytes"],
                                        nonfinite_docs=sum(r["nonfinite"] for r in sample),
                                        **fp16.combine_states(sample))
    return result


@torch.no_grad()
def worker(rank, args, docs, shards):
    device = torch.device("cuda", args.devices[rank])
    torch.cuda.set_device(device)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = load_teacher(args.model, device).requires_grad_(False).eval()
    nets = load_micro(args.ckpt_dir / RAW, model.config.get_text_config(), device)
    assert [i for _, i in nets] == fp16.ALL_LAYERS
    rows = []
    for meta, ids in docs[rank::args.gpus]:
        tokens = torch.tensor(ids.astype(np.int64)[None], device=device)
        if args.task == "mechanism":
            rows.extend(evaluate_mechanism_document(model, nets, tokens, meta))
        else:
            rows.extend(evaluate_document(model, nets, tokens, args.task, meta))
        print(f"[rank {rank}] {args.task} document {meta['index']} complete", flush=True)
    shards[rank] = rows


# Static cache accounting. Each component is one contiguous tensor with axes
# [layer, request, ...]. The cursor belongs to a request in each converted layer.
CONTEXTS = (8192, 32768, 65536, 131072)
PROBE_LENGTHS = (32768, 131072)
HEADROOM = 4 << 30


@dataclass(frozen=True)
class Component:
    layers: int
    shape: tuple[int, ...]
    dtype: torch.dtype

    @property
    def nbytes(self):
        return self.layers * math.prod(self.shape) * self.dtype.itemsize

    def allocate(self, batch, *, one_layer=False):
        return torch.empty(1 if one_layer else self.layers, batch, *self.shape,
                           dtype=self.dtype, device="cuda")


def gqa_layout(cfg, length, blockwise):
    layers = cfg.layer_types.count("full_attention")
    groups, width = cfg.num_key_value_heads, cfg.head_dim
    kv = Component(layers, (groups, START if blockwise else length, width), torch.bfloat16)
    layout = dict(keys=kv, values=kv)
    if blockwise:
        layout.update(priority=Component(layers, (groups, WINDOW + SLOTS), torch.float32),
                      cursor=Component(layers, (), torch.int64),
                      state=Component(layers, (groups, 4, 64, width // 4), torch.float16))
        assert layout["state"].nbytes // layers == groups * 32768
    return layout


def native_cache(model, cfg):
    """Read native cache dtypes from the installed Qwen kernels, including GDN."""
    full = [i for i, t in enumerate(cfg.layer_types) if t == "full_attention"]
    linear = [i for i, t in enumerate(cfg.layer_types) if t == "linear_attention"]
    assert len(full) + len(linear) == cfg.num_hidden_layers
    token = torch.zeros((1, 1), device=model.device, dtype=torch.long)
    cache = model.model(input_ids=token, use_cache=True).cache
    measured = cache_bytes(cache, full)
    channels = (2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim
                + cfg.linear_num_value_heads * cfg.linear_value_head_dim)
    conv = Component(len(linear), (channels, cfg.linear_conv_kernel_dim),
                     cache.get_conv_state(linear[0]).dtype)
    recurrent = Component(len(linear), (cfg.linear_num_value_heads, cfg.linear_key_head_dim,
                                        cfg.linear_value_head_dim),
                          cache.get_recurrent_state(linear[0]).dtype)
    for i in linear:
        for x, component in ((cache.get_conv_state(i), conv),
                             (cache.get_recurrent_state(i), recurrent)):
            assert x.shape == (1, *component.shape) and x.dtype == component.dtype
    for i in full:
        for x in (cache.layers[i].keys, cache.layers[i].values):
            assert x.shape == (1, cfg.num_key_value_heads, 1, cfg.head_dim)
            assert x.dtype == torch.bfloat16
    assert measured["backbone"] == conv.nbytes + recurrent.nbytes
    assert measured["attention"] == sum(c.nbytes for c in gqa_layout(cfg, 1, False).values())
    return dict(conv=conv, recurrent=recurrent), measured


def update_micro(net, state, key, value, q, logz, local, counts):
    """One independent write/read per batch row. Only the projection axes share work."""
    batch = len(q)
    u, eta, log_w, delta = (x.transpose(0, 1) for x in net.writes(key.transpose(0, 1)))
    v = value.float().reshape(batch, net.groups * net.blocks, net.dv)
    decayed = log_w.exp().unsqueeze(-1) * state.flatten(1, 2).float()
    pred = u.unsqueeze(-2) @ decayed
    write = eta * u
    nxt = decayed + write.unsqueeze(-1) * v.unsqueeze(-2) - (write + delta).unsqueeze(-1) * pred
    state.copy_(nxt.view_as(state))
    # Read after rounding the updated matrices into persistent FP16 storage.
    r = net.reads(q).permute(2, 0, 1, 3, 4)
    read = (r @ state.float()).transpose(2, 3).flatten(1, 2)
    local = local.unflatten(-1, (net.blocks, net.dv))
    gate = net.effective_gates(q, logz, counts, read, local)
    return (local + gate[..., None] * (read - local)).flatten(2)


def blockwise_step(net, cache, q, k, v):
    """Batched compact.step on a saturated cache with one eviction per KV group."""
    keys, values = cache["keys"], cache["values"]
    priority, cursor = cache["priority"], cache["cursor"]
    slot = (cursor % WINDOW)[:, None, None].expand(-1, net.groups, 1)
    minimum, index = priority[..., WINDOW:].min(-1, keepdim=True)
    incoming = priority.gather(2, slot)
    take = incoming > minimum
    priority.scatter_(2, index + WINDOW, torch.where(take, incoming, minimum))
    ring = (slot + SINKS).unsqueeze(-1).expand(-1, -1, -1, net.width)
    bank = (index + WINDOW + SINKS).unsqueeze(-1).expand_as(ring)
    outgoing = []
    for x, new in ((keys, k), (values, v)):
        old, candidate = x.gather(2, bank), x.gather(2, ring)
        outgoing.append(torch.where(take[..., None], old, candidate).squeeze(2))
        x.scatter_(2, bank, torch.where(take[..., None], candidate, old))
        x.scatter_(2, ring, new.transpose(1, 2))

    # As in HybridSwaRwkvAttention._local_attention_step, accumulate in FP32
    # without allocating an FP32 copy of the entire cache at the capacity limit.
    query = q.reshape(len(q) * net.groups, net.heads // net.groups, net.width)
    scores = torch.bmm(query, keys.flatten(0, 1).mT, out_dtype=torch.float32) * net.width**-0.5
    delta = scores[..., :SINKS + WINDOW].softmax(-1)[..., SINKS:].sum(1)
    priority[..., :WINDOW].add_(delta.view_as(priority[..., :WINDOW])).scatter_(2, slot, 0.0)
    cursor.add_(1)
    probs = scores.softmax(-1)
    high = probs.bfloat16()
    pair = torch.cat((high, (probs - high).bfloat16()), dim=1)
    hi, lo = torch.bmm(pair, values.flatten(0, 1), out_dtype=torch.float32).chunk(2, dim=1)
    local = (hi + lo).reshape(len(q), net.heads, net.width)
    logz = scores.logsumexp(-1).view(len(q), net.heads)
    return update_micro(net, cache["state"], *outgoing, q[:, 0], logz, local,
                        (cursor - START).clamp(max=fp16.CAP))


def decode_step(layer, net, cache, hidden, rotary):
    q, k, v, gate = projections(layer, hidden, rotary)
    if net is None:
        keys, values = cache["keys"], cache["values"]
        keys[:, :, -1:] = k.transpose(1, 2)
        values[:, :, -1:] = v.transpose(1, 2)
        # One decode query per head can attend to the entire cache. Treat each
        # group as an independent SDPA batch to avoid materializing repeated KV.
        batch, groups, _, width = keys.shape
        query = q.reshape(batch * groups, 1, -1, width)
        output = F.scaled_dot_product_attention(
            query, keys.flatten(0, 1)[:, None], values.flatten(0, 1)[:, None],
        ).reshape_as(q)
    else:
        output = blockwise_step(net, cache, q, k, v)[:, None]
    return layer.o_proj((output * gate.float()).flatten(2).to(hidden))


def run_layer(model, net, tensors, length, *, timing=False):
    """Exercise one GQA layer with synthetic, populated KV and real projection weights."""
    cache = {name: x[0] for name, x in tensors.items() if name not in ("conv", "recurrent")}
    batch = len(cache["keys"])
    cache["keys"].normal_()
    cache["values"].normal_()
    if net is not None:
        cache["state"].normal_(std=0.01)
        cache["priority"].uniform_()
        cache["cursor"].fill_(length - 1)
    cfg = model.config.get_text_config()
    layer = model.model.layers[cfg.layer_types.index("full_attention")].self_attn
    hidden = torch.randn(batch, 1, cfg.hidden_size, dtype=torch.bfloat16, device=model.device)
    pos = torch.full((batch, 1), length - 1, dtype=torch.long, device=model.device)
    rotary = model.model.rotary_emb(hidden, pos)
    step = partial(decode_step, layer, net, cache, hidden, rotary)
    output = step()
    if not torch.isfinite(output).all().item():
        raise FloatingPointError(f"Nonfinite decode at {length=}, {batch=}")
    if not timing:
        return
    for _ in range(3):
        step()
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(10):
        step()
    stop.record()
    stop.synchronize()
    ms = start.elapsed_time(stop) / 10
    return dict(ms_per_step=ms, tokens_per_second=1000 * batch / ms)


def probe(model, net, layout, length, batch, *, decode=False, timing=False):
    """Keep all cache components live through the step. Timing isolates just one layer."""
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = dict(batch=batch, baseline_bytes=baseline)
    stage = "allocation"
    try:
        tensors = {k: c.allocate(batch, one_layer=timing) for k, c in layout.items()}
        allocated = torch.cuda.memory_allocated() - baseline
        payload = {k: x.untyped_storage().nbytes() for k, x in tensors.items()}
        for k, spec in layout.items():
            assert payload[k] == batch * spec.nbytes // (spec.layers if timing else 1)
        assert allocated >= sum(payload.values())
        result.update(allocated_bytes=allocated, storage_bytes=payload)
        if decode or timing:
            stage = "decode"
            latency = run_layer(model, net, tensors, length, timing=timing)
            torch.cuda.synchronize()
            result["decode_ok"] = True
            if timing:
                result.update(latency)
        result["status"] = "ok"
    except torch.cuda.OutOfMemoryError as exc:
        result.update(status="oom", stage=stage, message=str(exc))
    result["peak_bytes_above_baseline"] = torch.cuda.max_memory_allocated() - baseline
    return result


def capacity(model, net, gqa, gdn, length, usable):
    layout = {**gqa, **gdn}
    gqa_bytes = sum(c.nbytes for c in gqa.values())
    gdn_bytes = sum(c.nbytes for c in gdn.values())
    total = gqa_bytes + gdn_bytes
    limit = usable // total
    single = probe(model, net, layout, length, 1)
    if single["status"] != "ok":
        raise RuntimeError(f"Single-request cache allocation failed: {single}")
    assert sum(single["storage_bytes"][k] for k in gqa) == gqa_bytes
    assert sum(single["storage_bytes"].values()) == total
    row = dict(gqa_bytes_per_request=gqa_bytes, gdn_bytes_per_request=gdn_bytes,
               total_bytes_per_request=total, budget_max_batch=limit, single_request=single)
    # First try the payload bound. If allocator rounding, fragmentation or
    # workspace prevents it, locate the largest successful batch below it.
    trials = []
    low, high = 0, limit
    while low < high:
        batch = high if not trials else (low + high + 1) // 2
        trial = probe(model, net, layout, length, batch, decode=True)
        trials.append(trial)
        if trial["status"] == "ok" and trial["allocated_bytes"] <= usable:
            low = batch
        else:
            high = batch - 1
    row.update(verified_max_batch=low, capacity_trials=trials)
    if length in PROBE_LENGTHS:
        row["layer_latency"] = [probe(model, net, gqa, length, b, timing=True)
                                for b in (1, 16, 64)]
    return row


def benchmark_model(path, checkpoint, device, total_vram):
    cfg = SimpleNamespace(**json.loads((path / "config.json").read_text())["text_config"])
    model = load_teacher(path, device).requires_grad_(False).eval()
    assert all(p.device == device for p in model.parameters())
    assert list(model.config.get_text_config().layer_types) == cfg.layer_types
    gdn, one_token = native_cache(model, cfg)
    # parameters() counts tied embedding/output weights once. load_teacher keeps
    # selected GDN parameters in FP32, so report actual and all-BF16 sizes.
    weights = sum(p.nbytes for p in model.parameters())
    bf16 = sum(p.numel() for p in model.parameters()) * torch.bfloat16.itemsize
    architecture = {k: getattr(cfg, k) for k in (
        "num_hidden_layers", "layer_types", "num_attention_heads", "num_key_value_heads",
        "head_dim", "linear_conv_kernel_dim", "linear_num_key_heads", "linear_num_value_heads",
        "linear_key_head_dim", "linear_value_head_dim",
    )}
    architecture.update(gqa_layers=cfg.layer_types.count("full_attention"),
                        gdn_layers=cfg.layer_types.count("linear_attention"),
                        bf16_weight_bytes=bf16, resident_parameter_bytes=weights)
    result = dict(model=path.name, architecture=architecture, one_token_cache=one_token,
                  gdn={k: dict(shape_per_layer=c.shape, dtype=str(c.dtype), bytes=c.nbytes)
                       for k, c in gdn.items()})
    for mode in ("blockwise_rwkv7", "original"):
        blockwise = mode == "blockwise_rwkv7"
        nets = load_micro(checkpoint, cfg, device) if blockwise else {}
        net = next(iter(nets.values()), None)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        resident = torch.cuda.memory_allocated()
        usable = total_vram - resident - HEADROOM
        contexts = {}
        result[mode] = dict(resident_bytes=resident, usable_cache_bytes=usable,
                            free_before_probes=torch.cuda.mem_get_info()[0], contexts=contexts)
        for length in CONTEXTS:
            gqa = gqa_layout(cfg, length, blockwise)
            row = capacity(model, net, gqa, gdn, length, usable)
            contexts[length] = row
            if not blockwise and length in PROBE_LENGTHS:
                other = result["blockwise_rwkv7"]["contexts"][length]["verified_max_batch"]
                if other > 0:
                    # Attempt the same full batch on the original model without
                    # the additional micro-head parameters resident on the GPU.
                    row["at_blockwise_batch"] = probe(model, None, {**gqa, **gdn}, length, other)
            print(f"{path.name} {mode} {length}: verified batch {row['verified_max_batch']} "
                  f"of {row['budget_max_batch']}", flush=True)
        del net, nets
    return result


@torch.no_grad()
def systems(args):
    device = torch.device("cuda", args.devices[0])
    torch.cuda.set_device(device)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    name = torch.cuda.get_device_name()
    total = torch.cuda.get_device_properties(device).total_memory
    models = {}
    for label, path, directory in (("2B", args.model, RAW),
                                   ("27B", args.model_27b, RAW + "-27b")):
        models[label] = benchmark_model(path, args.ckpt_dir / directory, device, total)
        gc.collect()
        torch.cuda.empty_cache()
    return dict(task="systems", seed=SEED, gpu=name, torch=torch.__version__,
                sinks=SINKS, window=WINDOW, slots=SLOTS, gamma_cap=1.0,
                total_vram_bytes=total, runtime_headroom_bytes=HEADROOM,
                cache_measurement=(
                    "Static tensors across all GQA and GDN layers. Capacity subtracts live "
                    "model allocations and runtime headroom. Each successful capacity trial "
                    "includes a batched step on the first GQA layer."
                ),
                latency_measurement=(
                    "One saturated GQA layer with synthetic cache and hidden inputs, real "
                    "projections, attention, cache update and output projection. Blockwise "
                    "includes FP16 write, read and gate. CUDA event mean of 10 steps after "
                    "4 warmups, with only the measured layer's cache allocated."
                ), models=models)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=OUTPUTS, required=True)
    parser.add_argument("--gpus", type=int, help="Number of visible GPUs to use (default 4/1/3)")
    parser.add_argument("--model", type=Path, default=Path("~/Weights/Qwen/Qwen3.5-2B"))
    parser.add_argument("--model-27b", type=Path, default=Path("~/Weights/Qwen/Qwen3.5-27B"))
    parser.add_argument("--data-dir", type=Path, default=PAPER / "build/data")
    parser.add_argument("--parquet", type=Path, default=Path(
        "~/Datasets/uncheatable-eval-2026-07/data/test-00000-of-00001.parquet"))
    parser.add_argument("--ckpt-dir", type=Path, default=PAPER / "evidence/grouped")
    parser.add_argument("--out-dir", type=Path, default=PAPER / "build")
    args = parser.parse_args()
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser())
    devices = DEVICES[args.task]
    if args.gpus is None:
        args.gpus = len(devices)
    if args.gpus < 1 or (args.task == "systems" and args.gpus != 1):
        parser.error("--gpus must be positive and must be 1 for systems")
    visible = torch.cuda.device_count()
    if visible < args.gpus:
        parser.error(f"Expected {args.gpus} GPUs, found {visible} visible")
    # Use logical indices after any caller-provided CUDA_VISIBLE_DEVICES mask.
    args.devices = (devices[:args.gpus] if visible >= 8 and args.gpus <= len(devices)
                    else tuple(range(args.gpus)))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.task == "systems":
        result = systems(args)
    elif args.task == "adaptive":
        result = run_adaptive_study(args)
    elif args.task == "diag_ablation":
        result = run_diag_ablation(args)
    else:
        docs = (papers(args) if args.task in ("64k", "mechanism")
                else heldout_documents(args.data_dir))
        with mp.get_context("spawn").Manager() as manager:
            shards = manager.dict()
            mp.spawn(worker, args=(args, docs, shards), nprocs=args.gpus)
            rows = [r for rank in range(args.gpus) for r in shards[rank]]
        result = (mechanism_result(docs, rows) if args.task == "mechanism"
                  else document_result(args.task, docs, rows))
        result["model"] = args.model.name
    path = args.out_dir / OUTPUTS[args.task]
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(fp16.json_safe(result), indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
    print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
