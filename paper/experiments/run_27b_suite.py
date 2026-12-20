"""Fit, align and evaluate the byte-matched Qwen3.5-27B policies.

    CUDA_VISIBLE_DEVICES=4,5,6,7 .venv/bin/python -m paper.experiments.run_27b_suite

Select stages with --stages fit,align,eval8k,eval32k. Use --resume with the same
inputs and directories to reuse completed stages, layers, policies and documents.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import sys
from contextlib import ExitStack, contextmanager
from functools import partial
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "4,5,6,7")

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from any2rwkv.tmix.micro_dplr import MicroHeadDPLR, sequential_dplr_scan
from paper.experiments.check_read import load_teacher
from paper.experiments.group_data import evictions, projections, retain, training_case
from paper.experiments.grouped import GroupedState
from paper.experiments.micro_eval import CHUNK, boundary_blend

SEED, ALIGN_SEED = 20270104, 20270105
GPUS, BLOCKS, RANK = 4, 4, 64
SHORT, LONG, LONG64 = 8192, 32768, 65536
SINKS, WINDOW, SLOTS = 4, 1024, 384
START = SINKS + WINDOW + SLOTS
N_TRAIN = SHORT - START
SIGNED, MICRO, MICRO_EXT = "signed-kl-27b", "micro-ortho-27b", "micro-ortho-27b-ext"
INITIAL = {MICRO: MICRO + "-lw", MICRO_EXT: MICRO + "-lw", SIGNED: "signed-27b"}
SEGMENTS = {"0-4K": (0, 4096), "4-8K": (4096, SHORT),
            "8-16K": (SHORT, 16384), "16-32K": (16384, LONG)}
SEGMENTS64 = {**SEGMENTS, "32-64K": (LONG, LONG64)}
FILES = {
    "fit": "v2_27b_fit.json",
    "align": "v2_27b_align.json",
    "eval8k": "v2_27b_8k_fp16.json",
    "eval32k": "v2_27b_32k_fp16.json",
    "eval64k": "v2_27b_64k_fp16.json",
    "align_ext": "v2_27b_align_ext.json",
    "eval8k_ext": "v2_27b_8k_ext_fp16.json",
    "eval32k_ext": "v2_27b_32k_ext_fp16.json",
    "eval64k_ext": "v2_27b_64k_ext_fp16.json",
}


def geometry(model):
    cfg = model.config.get_text_config()
    layers = [i for i, kind in enumerate(cfg.layer_types) if kind == "full_attention"]
    actual = [i for i, layer in enumerate(model.model.layers) if hasattr(layer, "self_attn")]
    heads, groups, width = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    if (layers != actual or len(model.model.layers) != cfg.num_hidden_layers
            or (cfg.num_hidden_layers, len(layers), heads, groups, width) != (64, 16, 24, 4, 256)):
        raise ValueError(f"Unexpected Qwen3.5-27B configuration: {layers=}, {heads=}, "
                         f"{groups=}, {width=}")
    dims = dict(heads=heads, groups=groups, width=width, rank=RANK)
    state = groups * BLOCKS * RANK * (width // BLOCKS) * torch.float16.itemsize
    slot = groups * (2 * width * torch.bfloat16.itemsize + torch.float32.itemsize)
    extra, unused = divmod(state, slot)
    assert (state, slot, extra, unused) == (131072, 4112, 31, 3600)
    return dict(num_hidden_layers=cfg.num_hidden_layers, layers=layers, dims=dims,
                group_size=heads // groups, blocks=BLOCKS, block_dim=width // BLOCKS,
                gamma_cap=1.0, state_bytes=state, slot_bytes=slot, extra_slots=extra,
                unused_bytes=unused, sinks=SINKS, window=WINDOW, slots=SLOTS,
                exact_positions=START, n_train=N_TRAIN)


def mixed_rows(data, n_align=32):
    mixed = np.memmap(data / "mixed_8192.bin", mode="r", dtype="<u4").reshape(-1, SHORT)
    fit = np.random.default_rng(SEED).choice(len(mixed), 16, replace=False)
    remaining = np.setdiff1d(np.arange(len(mixed)), fit)
    align = np.random.default_rng(ALIGN_SEED).choice(remaining, n_align, replace=False)
    indices = np.concatenate((fit, align))
    records = [dict(index=int(i), sha256=hashlib.sha256(mixed[i]).hexdigest()) for i in indices]
    if len({r["sha256"] for r in records}) != len(records):
        raise ValueError("Duplicate mixed sequences in the fit/alignment splits")
    return mixed, records


def papers64k(data_dir, parquet, teacher):
    from transformers import AutoTokenizer

    from paper.experiments.sample import records as parquet_records

    heldout = json.loads((data_dir / "heldout.json").read_text())
    long_docs = json.loads((data_dir / "long.json").read_text())
    exclude = {r["row"] for r in heldout + long_docs[:6]}
    tok = AutoTokenizer.from_pretrained(teacher)
    docs, meta, seen = [], [], set()
    for row, rec in enumerate(parquet_records(parquet, ["category", "untruncated_content"])):
        cat, text = rec["category"], rec["untruncated_content"]
        if row in exclude or not (cat or "").startswith("arxiv_") or not text:
            continue
        ids = tok.encode(text, add_special_tokens=False)
        if len(ids) < LONG64:
            continue
        tokens = np.asarray(ids[:LONG64], dtype="<u4")
        digest = hashlib.sha256(tokens).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        meta.append(dict(source=cat, row=row, category=cat, digest=digest, orig_tokens=len(ids)))
        docs.append(tokens)
        if len(docs) == 16:
            break
    return range(len(docs)), np.stack(docs, axis=0), meta


def documents(data, split, indices):
    tokens = np.load(data / f"{split}.npy", mmap_mode="r")
    meta = json.loads((data / f"{split}.json").read_text())
    length = LONG if split == "long" else SHORT
    if tokens.shape != (len(meta), length):
        raise ValueError(f"Unexpected {split} data shape {tokens.shape}")
    for i in indices:
        if hashlib.sha256(tokens[i].astype("<u4")).hexdigest() != meta[i]["digest"]:
            raise ValueError(f"Document digest mismatch in {split}[{i}]")
    return tokens, meta


def evaluation_data(data, stage, parquet=None, teacher=None):
    if stage in ("eval64k", "eval64k_ext"):
        return papers64k(data, parquet, teacher)
    if stage in ("eval8k", "eval8k_ext"):
        indices = range(32, 64)
        tokens, meta = documents(data, "heldout", indices)
        if sum(meta[i]["source"] == "math" for i in indices) != 16:
            raise ValueError("Expected 16 math and 16 papers/code documents")
    else:
        indices = range(12)
        tokens, meta = documents(data, "long", indices)
        heldout = json.loads((data / "heldout.json").read_text())
        excluded = {r["row"] for r in heldout if r["source"] != "math"}
        long_rows = {meta[i]["row"] for i in indices}
        if (len(long_rows) != len(indices) or long_rows & excluded
                or any(not meta[i]["source"].startswith("arxiv_") for i in indices)):
            raise ValueError("Expected 12 disjoint scientific documents")

    # Use the same 96-token signatures as sample.select to detect duplicates and overlaps.
    signatures = {tokens[i, 128:224].astype("<u4").tobytes() for i in indices}
    if len(signatures) != len(indices):
        raise ValueError("Duplicate evaluation document")
    if (data / "mixed_8192.bin").exists():
        mixed, records = mixed_rows(data)
        training = mixed[[r["index"] for r in records]].tobytes()
        if any(sig in training for sig in signatures):
            raise ValueError("Overlap with fit/alignment data")
    return indices, tokens, meta


def token_ids(row, device):
    return torch.tensor(row[None].astype(np.int64), device=device)


def save_net(net, root, name, index):
    path = root / name / f"{index}.safetensors"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    save_file(net.state_dict(), tmp)
    tmp.replace(path)


def load_nets(root, name, geo, device):
    nets = torch.nn.ModuleDict()
    for index in geo["layers"]:
        if name in (MICRO, MICRO_EXT, INITIAL[MICRO]):
            net = MicroHeadDPLR(**geo["dims"], blocks=BLOCKS, gamma_cap=1.0)
        else:
            net = GroupedState(**geo["dims"])
        net.load_state_dict(load_file(root / name / f"{index}.safetensors"))
        nets[str(index)] = net.to(device)
    return nets


@torch.no_grad()
def capture(model, layers, rows, device):
    """Keep only evictions and boundary targets for this worker's layers on its GPU."""
    cases = {i: [] for i in layers}
    weights = {i: model.model.layers[i].self_attn.o_proj.weight.detach().float() for i in layers}

    def collect(i, layer, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        case = training_case(layer, hidden, kwargs["position_embeddings"], CHUNK)
        case["query"] = case["query"].float()
        case["gate"] = case["gate"].float()
        case["q_ev_idx"] = torch.arange(CHUNK - 1, case["key"].size(1), CHUNK, device=device)
        target = (case.pop("far") - case["local"]) * case["mass"][..., None] * case["gate"]
        case["target"] = F.linear(target.flatten(1), weights[i])
        cases[i].append(case)

    with ExitStack() as hooks:
        for i in layers:
            attn = model.model.layers[i].self_attn
            hook = attn.register_forward_pre_hook(partial(collect, i), with_kwargs=True)
            hooks.enter_context(hook)
        for row in rows:
            model.model(input_ids=token_ids(row, device), use_cache=False)
    return cases, weights


def mass_logits(net, query, logz, counts):
    return (GroupedState.features(query, logz, counts) * net.ratio).sum(-1)


def correction(net, case):
    if isinstance(net, GroupedState):
        read, logits = net(case, chunk=CHUNK)
        change = (read - case["local"]) * (net.gain * logits.sigmoid())[..., None]
    else:
        change = boundary_blend(net, case) - case["local"]
        logits = mass_logits(net, case["query"], case["logz"], case["q_ev_idx"] + 1)
    return change * case["gate"], logits


def fit_loss(net, case, weight):
    change, logits = correction(net, case)
    target = case["target"]
    diff = F.linear(change.flatten(1), weight) - target
    return diff.square().sum() / target.square().sum(), F.binary_cross_entropy_with_logits(
        logits, case["mass"],
    )


@torch.no_grad()
def dev_nmse(net, dev, weight):
    return torch.stack([fit_loss(net, case, weight)[0] for case in dev]).mean().item()


def optimizer(nets, lr, steps):
    opt = torch.optim.AdamW(nets.parameters(), lr=lr, weight_decay=0.1)
    return opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.1)


def update(nets, opt, sched):
    norm = torch.nn.utils.clip_grad_norm_(nets.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    sched.step()
    return norm.item()


def train_layer(net, train, weight, seed):
    opt, sched = optimizer(net, 2e-3, 64)
    generator = torch.Generator().manual_seed(seed)
    for step in range(64):
        if step % len(train) == 0:
            order = torch.randperm(len(train), generator=generator).tolist()
        opt.zero_grad(set_to_none=True)
        nmse, bce = fit_loss(net, train[order[step % len(train)]], weight)
        (nmse + 0.25 * bce).backward()
        update(net, opt, sched)


def calibration_terms(net, case, weight):
    """Per-token quadratic in effective gates, normalized by document target energy."""
    key, value, q = (case[k] for k in ("key", "value", "query"))
    counts, z = case["q_ev_idx"] + 1, case["logz"]
    base = mass_logits(net, q, z, counts).sigmoid()
    if isinstance(net, GroupedState):
        read, state = net.sequential(key, value, q, dtype=torch.bfloat16, stride=CHUNK)
        assert state.nbytes == 131072
        shift = torch.zeros_like(base[..., None])
        blocks = 1
    else:
        blocks = net.blocks
        u, eta, log_w, delta = net.writes(key)
        v = value.float().unflatten(-1, (blocks, net.dv)).transpose(1, 2).flatten(0, 1)
        states, state, overflows = sequential_dplr_scan(
            u, v, eta, log_w, delta, chunk=CHUNK, state_dtype=torch.float16,
        )
        assert not overflows and state.nbytes == 131072
        raw = net.reads(q) @ states.unflatten(0, (net.groups, blocks))
        read = raw.permute(2, 0, 3, 1, 4).flatten(1, 2)
        # A neutral base logit exposes the learned additive block logit independently
        # of the gain. The gain acts *before* this shift in effective_gates.
        neutral = copy.deepcopy(net)
        neutral.ratio.zero_()
        neutral.gain.fill_(1)
        local = case["local"].unflatten(-1, (blocks, net.dv))
        shift = torch.logit(neutral.effective_gates(q, z, counts, read, local), eps=1e-7)
        read = read.flatten(2)
    cols = net.heads * blocks
    pred = ((read - case["local"]) * case["gate"]).reshape(len(q), cols, -1)
    x = torch.einsum("tcd,ocd->tco", pred, weight.unflatten(1, (cols, -1)))
    y = case["target"]
    energy = y.square().sum()
    return base, shift, (x @ x.mT) / energy, (x @ y.unsqueeze(-1)).squeeze(-1) / energy


@torch.no_grad()
def calibrate(net, dev, weight):
    """32 bounded coordinate sweeps with one shared scalar per query head."""
    rows = [calibration_terms(net, c, weight) for c in dev]
    p, shift, gram, corr = (torch.cat(x).double() for x in zip(*rows, strict=True))
    blocks = shift.size(-1)
    gain = net.gain.reshape(net.heads, blocks)[:, 0].double().clone()
    if blocks == 1:
        # The signed response is linear, as in train_group.calibrate.
        gram = (gram * p[:, :, None] * p[:, None, :]).sum(0)
        corr = (corr * p).sum(0)
        for _ in range(32):
            for h in range(net.heads):
                gain[h] += (corr[h] - gram[h] @ gain) / gram[h, h]
                gain[h].clamp_(0, 1)
        net.gain.copy_(gain)
        return

    # Minimize the nonlinear micro response in [0,1] with a shrinking grid.
    # Include the current gain in every search and update all cross-head terms.
    def gates(prob, offset):
        return (torch.logit(prob.clamp(1e-6, 1 - 1e-6)) + offset).sigmoid()

    current = gates((p * gain)[..., None], shift).flatten(1)
    grid = torch.linspace(-1, 1, 33, device=p.device, dtype=p.dtype)
    for sweep in range(32):
        for h in range(net.heads):
            col = slice(h * blocks, (h + 1) * blocks)
            trial = (gain[h] + grid * 0.5 ** (sweep // 2)).clamp(0, 1)
            proposed = gates(p[:, h, None, None] * trial[:, None], shift[:, h, None, :])
            delta = proposed - current[:, None, col]
            grad = (gram[:, col] @ current[..., None]).squeeze(-1) - corr[:, col]
            cost = (delta * (delta @ gram[:, col, col] + 2 * grad[:, None])).sum((0, 2))
            best = cost.argmin().reshape(1)
            gain[h] = trial.index_select(0, best)[0]
            current[:, col] = proposed.index_select(1, best).squeeze(1)
    net.gain.copy_(gain[:, None])


def fit_layer(args, index, cases, weight, geo):
    seed = SEED + index
    torch.manual_seed(seed)
    train, dev = cases[:16], cases[16:]
    signed = GroupedState(**geo["dims"]).to(weight.device)
    signed.initialize_mass(train, CHUNK)
    stats = dict(signed_init=dev_nmse(signed, dev, weight))
    train_layer(signed, train, weight, seed)
    calibrate(signed, dev, weight)
    stats["signed_64"] = dev_nmse(signed, dev, weight)
    save_net(signed, args.ckpt_dir, INITIAL[SIGNED], index)

    torch.manual_seed(seed)
    micro = MicroHeadDPLR.from_grouped_state(signed, blocks=BLOCKS, gamma_cap=1.0).to(weight.device)
    with torch.no_grad():
        errors = []
        for case in dev:
            ref, _ = correction(signed, case)
            actual, _ = correction(micro, case)
            errors.append((actual - ref).abs().amax().item())
        stats["init_max_abs"] = max(errors)
        if not stats["init_max_abs"] < 1e-4:
            raise ValueError(f"Layer {index} inheritance failed: {errors}")
    stats["micro_init"] = dev_nmse(micro, dev, weight)
    train_layer(micro, train, weight, seed)
    calibrate(micro, dev, weight)
    stats["micro_64"] = dev_nmse(micro, dev, weight)
    save_net(micro, args.ckpt_dir, INITIAL[MICRO], index)
    return stats


def gate_stats(base, gate, read, local, segs=SEGMENTS):
    """Mean per eviction and head, with L2 norms over the complete head width."""
    change = (gate[..., None] * (read - local)).flatten(2)
    relative = change.norm(dim=-1) / local.flatten(2).norm(dim=-1).clamp_min(1e-12)
    base_h = base.mean(-1) if base.ndim == 3 else base
    values = torch.stack((base_h, gate.mean(-1), read.flatten(2).norm(dim=-1), relative))
    return torch.stack([values[:, max(0, a - START):b - START].mean((1, 2))
                        for a, b in segs.values()])


def sequential(net, key, value, query, logz, local, cap, diagnostics, *,
               count_mode="raw", gate_scale=1.0, segs=SEGMENTS):
    if isinstance(net, GroupedState):
        read, state = net.sequential(key, value, query, dtype=torch.bfloat16)
        counts = torch.arange(1, len(query) + 1, device=query.device)
        if cap is not None:
            counts = counts.clamp_max(cap)
        base = net.logits(query, logz, counts).sigmoid()
        gate = net.gain * base
        if diagnostics is not None:
            diagnostics.append(gate_stats(base, gate[..., None], read[:, :, None],
                                          local[:, :, None], segs))
        blended = torch.lerp(local, read, gate[..., None])
        assert state.dtype == torch.bfloat16
    else:
        effective = net.effective_gates

        def observe(q, z, counts, read, retained):
            gate = effective(q, z, counts, read, retained)
            if gate_scale != 1.0:
                gate = gate * gate_scale
            if diagnostics is not None:
                if counts.ndim == 1:
                    base = mass_logits(net, q, z, counts).sigmoid()
                else:
                    rep = net.heads // net.groups
                    c_hb = counts.float().clamp_min(1e-6).repeat_interleave(rep, dim=1)
                    q_part = (
                        (q.float() * net.ratio[:, :net.width]).sum(-1)
                        + z.float() * net.ratio[:, -3]
                        + net.ratio[:, -1]
                    )
                    base = (q_part.unsqueeze(-1)
                            + net.ratio[:, -2][None, :, None] * c_hb.log()).sigmoid()
                diagnostics.append(gate_stats(base, gate, read, retained, segs))
            return gate

        # Observe the actual rounded reads in the deployment path without replaying it.
        with patch.object(net, "effective_gates", observe):
            blended, state = net.sequential_blend(
                key, value, query, logz, local, state_dtype=torch.float16,
                clamp_counts=cap, count_mode=count_mode, gate_scale=1.0,
            )
        assert state.dtype == torch.float16
    assert state.nbytes == state.untyped_storage().nbytes() == 131072
    return blended


def student_attention(layer, net, slots, cap, diagnostics, training, count_mode, gate_scale, segs,
                      *, hidden_states, position_embeddings, **kwargs):
    q, k, v, gate = projections(layer, hidden_states, position_embeddings)
    local, logz, trace, _, start = retain(q, k, v, slots, WINDOW, SINKS)
    if net is not None:
        key, value = evictions(k, v, trace, start)
        query, z, retained = q[0, start:], logz[0, start:], local[0, start:]
        if not training:
            tail = sequential(net, key, value, query, z, retained, cap, diagnostics,
                              count_mode=count_mode, gate_scale=gate_scale, segs=segs)
        elif isinstance(net, GroupedState):
            read = net.parallel(key, value, query, chunk=CHUNK)
            counts = torch.arange(1, len(query) + 1, device=q.device)
            prob = net.gain * net.logits(query, z, counts).sigmoid()
            tail = torch.lerp(retained, read, prob[..., None])
        else:
            tail, _ = net.parallel_blend(key, value, query, z, retained, chunk=CHUNK, s_batch=32)
        local = torch.cat((local[:, :start], tail[None]), dim=1)
    return layer.o_proj((local * gate.float()).flatten(2).to(hidden_states)), None


def checkpoint_decoder(forward, hidden_states, **kwargs):
    # The prefix and embeddings are frozen. Seed autograd at the first patched decoder.
    return checkpoint(forward, hidden_states.requires_grad_(True), use_reentrant=False, **kwargs)


@contextmanager
def policy(model, layers, nets, *, slots=SLOTS, cap=None, diagnostics=None, training=False,
           count_mode="raw", gate_scales=None, segs=SEGMENTS):
    with ExitStack() as stack:
        for i in layers:
            attn = model.model.layers[i].self_attn
            net = None if nets is None else nets[str(i)]
            gs = 1.0 if gate_scales is None else gate_scales.get(i, 1.0)
            fn = partial(student_attention, attn, net, slots, cap, diagnostics, training,
                         count_mode, gs, segs)
            stack.enter_context(patch.object(attn, "forward", fn))
        if training:
            for decoder in model.model.layers[layers[0]:]:
                fn = partial(checkpoint_decoder, decoder.forward)
                stack.enter_context(patch.object(decoder, "forward", fn))
        yield


def log_probs(model, tokens, positions):
    hidden = model.model(input_ids=tokens, use_cache=False).last_hidden_state[0, positions]
    return model.lm_head(hidden).float().log_softmax(-1)


def align_step(model, layers, nets, tokens, positions):
    with torch.no_grad():
        teacher = log_probs(model, tokens, positions)
    # Non-reentrant checkpoint replay must see precisely the same patched attention.
    with policy(model, layers, nets, training=True):
        student = log_probs(model, tokens, positions)
        loss = (teacher.exp() * (teacher - student)).sum(-1).mean()
        loss.backward()
    return loss.item()


def beta_stats(nets):
    # The final features are log Z_local, log n, and a constant, in that order.
    beta = torch.stack([net.ratio[:, -2].detach() for net in nets.values()]).double().cpu().numpy()
    delta = beta * math.log((LONG - START) / N_TRAIN)

    def summary(x):
        return dict(min=float(x.min()), median=float(np.median(x)), max=float(x.max()))

    return dict(heads=beta.size, n_8k=N_TRAIN, n_32k=LONG - START, beta=summary(beta),
                added_logit=summary(delta), odds_multiplier=summary(np.exp(delta)),
                beta_by_layer=dict(zip(nets.keys(), beta.tolist(), strict=True)))


def align(args, model, geo, device, name, mixed, records):
    nets = load_nets(args.ckpt_dir, INITIAL[name], geo, device)
    opt, sched = optimizer(nets, 5e-4, 32)
    generator = torch.Generator(device=device).manual_seed(ALIGN_SEED)
    history = []
    torch.cuda.reset_peak_memory_stats(device)
    for step, row in enumerate(records, 1):
        tokens = token_ids(mixed[row["index"]], device)
        positions = torch.randperm(N_TRAIN, generator=generator, device=device)[:512] + START
        opt.zero_grad(set_to_none=True)
        kl = align_step(model, geo["layers"], nets, tokens, positions)
        norm = update(nets, opt, sched)
        peak = torch.cuda.max_memory_allocated(device)
        history.append(dict(step=step, kl=kl, grad_norm=norm, peak_bytes=peak))
        print(f"{name} {step}/32  KL {kl:.6f}  peak {peak / 1e9:.2f} GB", flush=True)
    for index, net in nets.items():
        save_net(net, args.ckpt_dir, name, index)
    result = dict(history=history)
    if name == MICRO:
        result["beta_stats"] = beta_stats(nets)
    return result


def summarize_gates(diagnostics, segs=SEGMENTS):
    labels = ("base_gate", "effective_block_gate", "read_norm", "relative_correction_norm")
    values = torch.stack(diagnostics).mean(0).tolist()
    return {seg: dict(zip(labels, row, strict=True))
            for seg, row in zip(segs, values, strict=True)}


def score_student(model, tokens, teacher, student, segs=None):
    """Score one student against teacher in 512-token chunks to keep 64K VRAM bounded."""
    labels = tokens.roll(-1, dims=1)
    chunks = []
    for start in range(0, tokens.size(1), 512):
        part = slice(start, start + 512)
        y = labels[0, part, None]
        logp = model.lm_head(teacher[0, part]).float().log_softmax(-1)
        prob = logp.exp()
        original = -logp.gather(-1, y).squeeze(-1)
        logq = model.lm_head(student[0, part]).float().log_softmax(-1)
        kl = ((logp - logq) * prob).sum(-1)
        loss = -logq.gather(-1, y).squeeze(-1)
        chunks.append(torch.stack((kl, loss, original)))
        del logp, prob, logq
    kl, nll, teacher_nll = torch.cat(chunks, dim=1).double().cpu()
    row = dict(kl=kl.mean().item(), nll=nll[:-1].mean().item(),
               teacher_nll=teacher_nll[:-1].mean().item(), prefix=kl[:START].mean().item(),
               tail=kl[4096:].mean().item())
    if segs is not None:
        row["seg_kls"] = {s: kl[a:b].mean().item() for s, (a, b) in segs.items()}
        row["seg_nlls"] = {s: nll[:-1][a:b].mean().item() for s, (a, b) in segs.items()}
    return row


def align_ext(args, rank, model, geo, device, mixed, records):
    import torch.distributed as dist

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29517")
    dist.init_process_group("nccl", rank=rank, world_size=GPUS)
    try:
        nets = load_nets(args.ckpt_dir, INITIAL[MICRO_EXT], geo, device)
        steps = len(records) // GPUS
        opt, sched = optimizer(nets, 4e-4, steps)
        history = []
        torch.cuda.reset_peak_memory_stats(device)
        for step in range(steps):
            row = records[step * GPUS + rank]
            gen = torch.Generator(device=device).manual_seed(ALIGN_SEED + step * GPUS + rank)
            tokens = token_ids(mixed[row["index"]], device)
            positions = torch.randperm(N_TRAIN, generator=gen, device=device)[:1024] + START
            opt.zero_grad(set_to_none=True)
            kl = align_step(model, geo["layers"], nets, tokens, positions)
            for p in nets.parameters():
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
            kl_t = torch.tensor(kl, device=device)
            dist.all_reduce(kl_t, op=dist.ReduceOp.AVG)
            norm = update(nets, opt, sched)
            peak = torch.cuda.max_memory_allocated(device)
            if rank == 0:
                history.append(dict(step=step + 1, kl=kl_t.item(), grad_norm=norm, peak_bytes=peak))
                if (step + 1) % 8 == 0 or step == 0:
                    print(f"{MICRO_EXT} {step + 1}/{steps}  KL {kl_t.item():.6f}  "
                          f"peak {peak / 1e9:.2f} GB", flush=True)
        if rank == 0:
            for index, net in nets.items():
                save_net(net, args.ckpt_dir, MICRO_EXT, index)
            return dict(history=history, beta_stats=beta_stats(nets),
                        steps=steps, batch_size=GPUS, positions_per_doc=1024, lr=4e-4)
        return None
    finally:
        dist.destroy_process_group()


@torch.no_grad()
def evaluate(model, geo, nets, tokens, index, meta, *, stage="eval32k"):
    is64 = tokens.size(1) == LONG64
    is_long = tokens.size(1) in (LONG, LONG64)
    segs = SEGMENTS64 if is64 else (SEGMENTS if is_long else None)
    teacher = model.model(input_ids=tokens, use_cache=False).last_hidden_state
    rows = []

    def run_one(mode, slots=SLOTS, modules=None, cap=None, count_mode="raw", gate_scales=None):
        diagnostics = [] if (is_long and modules is not None) else None
        with policy(model, geo["layers"], modules, slots=slots, cap=cap, diagnostics=diagnostics,
                    count_mode=count_mode, gate_scales=gate_scales, segs=segs or SEGMENTS):
            hidden = model.model(input_ids=tokens, use_cache=False).last_hidden_state
        row = score_student(model, tokens, teacher, hidden, segs)
        del hidden
        torch.cuda.empty_cache()
        extra = {}
        if diagnostics is not None:
            assert len(diagnostics) == len(geo["layers"])
            extra["gates"] = summarize_gates(diagnostics, segs)
        rows.append(dict(index=index, mode=mode, **meta, **row, **extra))

    for slots in (SLOTS, SLOTS + geo["extra_slots"]):
        run_one(f"keep-{slots}", slots=slots)
    for name, modules in nets.items():
        if not is_long:
            run_one(name, modules=modules)
        else:
            run_one(name, modules=modules, cap=None)
            run_one(name + "-clamp", modules=modules, cap=N_TRAIN)
            if name in (MICRO, MICRO_EXT) and stage in ("eval64k", "eval32k_ext", "eval64k_ext"):
                run_one(name + "-neff", modules=modules, cap=None, count_mode="neff_unit")
                run_one(name + "-clamp-l63half", modules=modules, cap=N_TRAIN,
                        gate_scales={geo["layers"][-1]: 0.5})
    torch.cuda.empty_cache()
    return rows


def bootstrap(docs, segment=None):
    """Resample paired documents, using the same draw for all policies and metrics."""
    modes = [r["mode"] for r in docs[0]]
    assert all([r["mode"] for r in doc] == modes for doc in docs)
    draws = np.random.default_rng(SEED).integers(len(docs), size=(10000, len(docs)))

    def estimate(x):
        lo, hi = np.quantile(x[draws].mean(axis=1), (0.025, 0.975))
        return dict(mean=float(x.mean()), ci95=[float(lo), float(hi)])

    stats = dict(documents=len(docs))
    for metric in ("kl", "nll"):
        def value(row):
            return row[metric] if segment is None else row[f"seg_{metric}s"][segment]

        values = np.array([[value(r) for r in doc] for doc in docs]).T
        means = {m: estimate(x) for m, x in zip(modes, values, strict=True)}
        diffs = {}
        for a, b in combinations(range(len(modes)), 2):
            delta = values[b] - values[a]
            diffs[f"{modes[b]} minus {modes[a]}"] = dict(
                **estimate(delta), wins=int((delta < 0).sum()), ties=int((delta == 0).sum()),
            )
        stats[metric] = dict(policies=means, differences=diffs)
    if segment is not None:
        stats["gates"] = {
            r["mode"]: {k: estimate(np.array([doc[i]["gates"][segment][k] for doc in docs]))
                        for k in r["gates"][segment]}
            for i, r in enumerate(docs[0]) if "gates" in r
        }
    return stats


def summarize_eval(stage, items):
    if stage in ("eval8k", "eval8k_ext"):
        indices = range(32, 64)
    elif stage in ("eval64k", "eval64k_ext"):
        indices = range(len(items))
    else:
        indices = range(12)
    docs = [items[str(i)] for i in indices]
    summary = dict(all=bootstrap(docs))
    if stage in ("eval8k", "eval8k_ext"):
        for name in ("math", "other"):
            subset = [d for d in docs if (d[0]["source"] == "math") == (name == "math")]
            assert len(subset) == 16
            summary[name] = bootstrap(subset)
    else:
        segs = SEGMENTS64 if stage in ("eval64k", "eval64k_ext") else SEGMENTS
        summary.update({s: bootstrap(docs, s) for s in segs})
    return dict(rows=[row for doc in docs for row in doc], bootstrap=summary,
                bootstrap_seed=SEED, bootstrap_draws=10000)


def write_json(path, result):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def rank_path(args, rank):
    return args.out_dir / f".{FILES[args.stage]}.rank{rank}.json"


def checkpoints_present(args, names, layers):
    return all((args.ckpt_dir / name / f"{i}.safetensors").is_file()
               for name in names for i in layers)


def worker(rank, args):
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(ALIGN_SEED if args.stage == "align" else SEED)
    path = rank_path(args, rank)
    previous = json.loads(path.read_text()) if args.resume and path.exists() else None
    items = previous["items"] if previous else {}
    progress = dict(items=items)

    def record(key, value):
        items[str(key)] = value
        write_json(path, progress)
        print(f"{args.stage} GPU {rank} finished {key}", flush=True)

    if args.stage in ("fit", "align", "align_ext"):
        n_align = 256 if args.stage == "align_ext" else 32
        mixed, records = mixed_rows(args.data_dir, n_align=n_align)
        progress["mixed"] = records[:16] if args.stage == "fit" else records[16:]
        if previous and previous["mixed"] != progress["mixed"]:
            raise ValueError("Mixed rows changed since the interrupted run")
        if previous:
            layers = previous["geometry"]["layers"]
            if args.stage == "fit":
                for i in layers[rank::GPUS]:
                    if not checkpoints_present(args, INITIAL.values(), [i]):
                        items.pop(str(i), None)
                if len(items) == len(layers[rank::GPUS]):
                    return
            elif checkpoints_present(args, items, layers) and items:
                return
            else:
                items.clear()
    else:
        indices, tokens, meta = evaluation_data(args.data_dir, args.stage,
                                                parquet=args.parquet, teacher=args.teacher)
        for i, doc in items.items():
            if doc[0]["digest"] != meta[int(i)]["digest"]:
                raise ValueError("Evaluation data changed since the interrupted run")
        if len(items) == len(indices[rank::GPUS]):
            return

    model = load_teacher(args.teacher, device).requires_grad_(False).eval()
    geo = progress["geometry"] = geometry(model)
    if args.stage == "fit":
        layers = [i for i in geo["layers"][rank::GPUS] if str(i) not in items]
        dev, _ = documents(args.data_dir, "heldout", range(2))
        rows = [mixed[r["index"]] for r in progress["mixed"]] + list(dev[:2])
        cases, weights = capture(model, layers, rows, device)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        for i in layers:
            stats = fit_layer(args, i, cases.pop(i), weights.pop(i), geo)
            print(f"Layer {i}  {stats}", flush=True)
            record(i, stats)
    elif args.stage == "align":
        name = (MICRO, SIGNED)[rank]
        record(name, align(args, model, geo, device, name, mixed, progress["mixed"]))
    elif args.stage == "align_ext":
        res = align_ext(args, rank, model, geo, device, mixed, progress["mixed"])
        if rank == 0:
            record(MICRO_EXT, res)
        else:
            write_json(path, progress)
    else:
        if args.stage in ("eval8k_ext", "eval32k_ext", "eval64k_ext"):
            names = (MICRO_EXT,)
        elif args.stage == "eval64k":
            names = (MICRO,)
        else:
            names = (SIGNED, MICRO)
        nets = {name: load_nets(args.ckpt_dir, name, geo, device).eval() for name in names}
        for i in indices[rank::GPUS]:
            if str(i) not in items:
                record(i, evaluate(model, geo, nets, token_ids(tokens[i], device), i, meta[i],
                                   stage=args.stage))


def run_stage(args):
    out = args.out_dir / FILES[args.stage]
    workers = 2 if args.stage == "align" else GPUS
    paths = [rank_path(args, rank) for rank in range(workers)]
    if args.resume and out.exists() and not any(p.exists() for p in paths):
        names = {"fit": INITIAL.values(), "align": (MICRO, SIGNED),
                 "align_ext": (MICRO_EXT,)}.get(args.stage, ())
        layers = json.loads(out.read_text())["geometry"]["layers"]
        if checkpoints_present(args, names, layers):
            print(f"Reusing {out}", flush=True)
            return
    mp.spawn(worker, args=(args,), nprocs=workers, join=True)
    parts = [json.loads(path.read_text()) for path in paths]
    geo = parts[0]["geometry"]
    assert all(part["geometry"] == geo for part in parts)
    items = {key: value for part in parts for key, value in part["items"].items()}
    if args.stage == "fit":
        layers = {str(i): items[str(i)] for i in geo["layers"]}
        result = dict(seed=SEED, mixed=parts[0]["mixed"], dev=[0, 1], layers=layers)
    elif args.stage == "align":
        assert parts[0]["mixed"] == parts[1]["mixed"]
        result = dict(seed=ALIGN_SEED, mixed=parts[0]["mixed"], policies=items,
                      beta_stats=items[MICRO].pop("beta_stats"))
    elif args.stage == "align_ext":
        result = dict(seed=ALIGN_SEED, mixed=parts[0]["mixed"], policies=items,
                      beta_stats=items[MICRO_EXT].pop("beta_stats"))
    else:
        result = summarize_eval(args.stage, items)
    write_json(out, dict(geometry=geo, **result))
    for path in paths:
        path.unlink()
    print(f"Saved {out}", flush=True)


def main():
    root = Path(__file__).resolve().parents[1] / "build"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stages", default="fit,align,eval8k,eval32k")
    parser.add_argument("--teacher", type=Path, default=Path.home() / "Weights/Qwen/Qwen3.5-27B")
    parser.add_argument("--data-dir", type=Path, default=root / "data")
    parser.add_argument("--ckpt-dir", type=Path, default=root / "checkpoints")
    parser.add_argument("--out-dir", type=Path, default=root / "results")
    parser.add_argument("--parquet", type=Path, default=Path.home() /
                        "Datasets/uncheatable-eval-2026-07/data/test-00000-of-00001.parquet")
    parser.add_argument("--resume", action="store_true",
                        help="Reuse complete and partial results with unchanged inputs.")
    args = parser.parse_args()
    stages = [s.strip() for s in args.stages.split(",")]
    if any(s not in FILES for s in stages) or len(set(stages)) != len(stages):
        parser.error(f"--stages must list distinct stages from {','.join(FILES)}")
    if torch.cuda.device_count() != GPUS:
        parser.error("Expose exactly four GPUs with CUDA_VISIBLE_DEVICES=4,5,6,7")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for args.stage in stages:
        run_stage(args)


if __name__ == "__main__":
    main()
