"""Layerwise fitting and paired evaluation for MicroHeadDPLR and LESSPositiveState."""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from any2rwkv.tmix.micro_dplr import LESSPositiveState, MicroHeadDPLR, chunk_dplr_scan

from .analyze import micro_results
from .check_read import load_teacher
from .group_data import evictions, projections, retain
from .grouped import GroupedState
from .interventions import dense_far
from .study import divergences

ALL_LAYERS = [3, 7, 11, 15, 19, 23]
CHUNK = 32
# Keep the exact cap used when fitting and scoring the archived checkpoints.
ARCHIVE_GAMMA = 1.0 - 1e-6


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
        if mode == "m0_kv":
            read, _ = exact_swa_full(q, k, v, window=window, sinks=sinks)
        elif mode == "m0_micro":
            local, logz = exact_swa_full(q, k, v, window=window, sinks=sinks)
            start0 = window + sinks
            if q.size(1) > start0:
                key0 = k[0, sinks : q.size(1) - window].transpose(0, 1).contiguous()
                val0 = v[0, sinks : q.size(1) - window].transpose(0, 1).contiguous()
                if use_fp16_seq:
                    tail, _ = net.sequential_blend(
                        key0,
                        val0,
                        q[0, start0:],
                        logz[0, start0:],
                        local[0, start0:],
                        state_dtype=torch.float16,
                        clamp_counts=clamp_counts,
                    )
                else:
                    tail, _ = net.parallel_blend(
                        key0,
                        val0,
                        q[0, start0:],
                        logz[0, start0:],
                        local[0, start0:],
                        chunk=32,
                        s_batch=32,
                        clamp_counts=clamp_counts,
                    )
                local[0, start0:] = tail
            read = local
        elif mode == "salience_kv":
            read, _, _, _, _ = retain(q, k, v, slots=slots, window=window, sinks=sinks)
        elif mode == "salience_orig_grouped":
            local, logz, trace, _, start = retain(q, k, v, slots=slots, window=window, sinks=sinks)
            if q.size(1) > start:
                key_ev, val_ev = evictions(k, v, trace, start)
                q_ev = q[0, start:]
                out_r = net.parallel(key_ev, val_ev, q_ev)
                counts = torch.arange(1, len(q_ev) + 1, device=q.device)
                if clamp_counts is not None:
                    counts = counts.clamp_max(clamp_counts)
                mass = net.gain * net.logits(q_ev, logz[0, start:], counts).sigmoid()
                local[0, start:] = torch.lerp(local[0, start:], out_r, mass[..., None])
            read = local
        elif mode == "salience_micro":
            local, logz, trace, _, start = retain(q, k, v, slots=slots, window=window, sinks=sinks)
            if q.size(1) > start:
                key_ev, val_ev = evictions(k, v, trace, start)
                q_ev = q[0, start:]
                if use_fp16_seq:
                    tail, _ = net.sequential_blend(
                        key_ev,
                        val_ev,
                        q_ev,
                        logz[0, start:],
                        local[0, start:],
                        state_dtype=torch.float16,
                        clamp_counts=clamp_counts,
                    )
                else:
                    tail, _ = net.parallel_blend(
                        key_ev,
                        val_ev,
                        q_ev,
                        logz[0, start:],
                        local[0, start:],
                        chunk=32,
                        s_batch=32,
                        clamp_counts=clamp_counts,
                    )
                local[0, start:] = tail
            read = local
        elif mode == "salience_less":
            local, logz, trace, _, start = retain(q, k, v, slots=slots, window=window, sinks=sinks)
            if q.size(1) > start:
                key_ev, val_ev = evictions(k, v, trace, start)
                q_ev = q[0, start:]
                if use_fp16_seq:
                    tail, _ = net.sequential_blend(
                        key_ev,
                        val_ev,
                        q_ev,
                        logz[0, start:],
                        local[0, start:],
                        state_dtype=torch.float16,
                        clamp_counts=clamp_counts,
                    )
                else:
                    tail, _ = net.parallel_blend(
                        key_ev,
                        val_ev,
                        q_ev,
                        logz[0, start:],
                        local[0, start:],
                        clamp_counts=clamp_counts,
                    )
                local[0, start:] = tail
            read = local
        else:
            raise ValueError(mode)
        return layer.o_proj((read * gate.float()).flatten(2).to(hidden_states)), None

    return forward_fn


@torch.no_grad()
def capture(model, tokens, device):
    hidden = {idx: [] for idx in ALL_LAYERS}
    with ExitStack() as stack:
        for idx in ALL_LAYERS:

            def hook(module, args, kwargs, index=idx):
                x = args[0] if args else kwargs["hidden_states"]
                hidden[index].append(x.detach().cpu())

            layer = model.model.layers[idx].self_attn
            stack.enter_context(layer.register_forward_pre_hook(hook, with_kwargs=True))
        for row in tokens:
            model.model(
                input_ids=torch.tensor(row[None].astype(np.int64), device=device), use_cache=False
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
def build_case(layer, rotary, hidden, o_proj, chronological):
    pos = torch.arange(hidden.size(1), device=hidden.device)[None]
    q, k, v, gate = projections(layer, hidden, rotary(hidden, pos))
    start = 1028 if chronological else 1412
    idx = torch.arange(start + CHUNK - 1, q.size(1), CHUNK, device=q.device)
    if chronological:
        key, value = (x[0, 4:-1024].transpose(0, 1).contiguous() for x in (k, v))
        local, logz, mass, far = window_targets(q, k, v, idx)
    else:
        local, logz, trace, geom, start = retain(q, k, v)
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
        q_ev_idx=idx - start,
        target_proj=target,
        target_energy=target.square().sum().item(),
    )


def boundary_blend(net, c):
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
    gate = net.effective_gates(c["query"], c["logz"], c["q_ev_idx"] + 1, read, local)
    return (local + gate[..., None] * (read - local)).flatten(2)


def fit_and_align(args):
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = load_teacher(args.teacher, device).requires_grad_(False).eval()
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    mixed = json.loads(args.observations.read_text())["development"]["mixed"]
    mixed_arr = np.memmap(args.mixed_bin, mode="r", dtype="<u4").reshape(-1, 8192)
    for row in mixed:
        if hashlib.sha256(mixed_arr[row["index"]]).hexdigest() != row["sha256"]:
            raise ValueError(f"Mixed input mismatch at index {row['index']}")
    train_idx = [r["index"] for r in mixed]
    heldout = np.load(args.heldout)
    if args.cached_6layers:
        blob = torch.load(args.cached_6layers, map_location="cpu", weights_only=True)
    else:
        blob = dict(
            train=capture(model, mixed_arr[train_idx[:16]], device),
            dev=capture(model, heldout[[0, 2, 4, 6, 1, 3, 5, 7]], device),
        )
    chronological = args.stage == "fit_m0"
    positive = args.stage == "fit_less"
    kda_only = args.stage == "fit_kda"
    nets = torch.nn.ModuleDict()
    layer_stats = {}
    for layer_idx in ALL_LAYERS:
        torch.manual_seed(20270104 + layer_idx)
        layer_mod = model.model.layers[layer_idx].self_attn
        o_proj = layer_mod.o_proj.weight.detach().float().to(device)
        if positive:
            net = LESSPositiveState().to(device)
        else:
            src = GroupedState(erase=True)
            src.load_state_dict(load_file(args.orig_dir / f"{layer_idx}.safetensors"))
            torch.manual_seed(20270104 + layer_idx)
            mode = "kda" if kda_only else "ortho_dplr"
            net = MicroHeadDPLR.from_grouped_state(
                src, mode=mode, gamma_cap=ARCHIVE_GAMMA
            ).to(device)

        def cases(split):
            return [
                build_case(layer_mod, model.model.rotary_emb, h.to(device), o_proj, chronological)
                for h in blob[split][layer_idx]
            ]

        tr_cases, dv_cases = cases("train"), cases("dev")

        def eval_nmse(cases):
            vals = []
            with torch.no_grad():
                for c in cases:
                    out = boundary_blend(net, c)
                    pred = F.linear(((out - c["local"]) * c["gate"]).flatten(1), o_proj)
                    vals.append(
                        (pred - c["target_proj"]).square().sum().item()
                        / (c["target_energy"] + 1e-12)
                    )
            return float(np.mean(vals))

        lr = 3e-3 if positive else 1.5e-3
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.1)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 64, eta_min=lr * 0.1)
        best_dev = eval_nmse(dv_cases)
        best_sd = copy.deepcopy(net.state_dict())
        for step in range(64):
            c = tr_cases[step % len(tr_cases)]
            out = boundary_blend(net, c)
            pred = F.linear(((out - c["local"]) * c["gate"]).flatten(1), o_proj)
            loss = (pred - c["target_proj"]).square().sum() / (c["target_energy"] + 1e-12)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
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
        (out_dir / "summary.json").write_text(
            json.dumps(dict(layerwise_dev_nmse=layer_stats), indent=2)
        )

    if chronological:
        save_fit()
        return

    torch.manual_seed(20270105)
    train_idx = train_idx[16:]

    def train_forward(layer_mod, net_mod, *, hidden_states, position_embeddings, **kwargs):
        q, k, v, gate = projections(layer_mod, hidden_states, position_embeddings)
        local, logz, trace, _, start = retain(q, k, v, slots=384, window=1024, sinks=4)
        key_ev, val_ev = evictions(k, v, trace, start)
        tail, _ = net_mod.parallel_blend(
            key_ev, val_ev, q[0, start:], logz[0, start:], local[0, start:]
        )
        combined = torch.cat((local[0, :start], tail), dim=0)
        return layer_mod.o_proj(
            (combined * gate[0].float()).flatten(1).to(hidden_states)
        ).unsqueeze(0), None

    def kl_step(tokens, positions):
        with torch.no_grad():
            x = model.model(input_ids=tokens, use_cache=False).last_hidden_state[0, positions]
            p = model.lm_head(x).float().log_softmax(-1)
        with ExitStack() as stack:
            for l_str, net_mod in nets.items():
                layer_mod = model.model.layers[int(l_str)].self_attn
                stack.enter_context(
                    patch.object(
                        layer_mod,
                        "forward",
                        lambda *a, _l=layer_mod, _n=net_mod, **kw: train_forward(_l, _n, **kw),
                    ),
                )
            y = model.model(input_ids=tokens, use_cache=False).last_hidden_state[0, positions]
        q_lp = model.lm_head(y).float().log_softmax(-1)
        return (p.exp() * (p - q_lp)).sum(-1).mean()

    opt = torch.optim.AdamW(nets.parameters(), lr=5e-4, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 32, eta_min=5e-5)
    heldout = np.load(args.heldout)
    val_ids = [torch.tensor(heldout[i : i + 1].astype(np.int64), device=device) for i in (0, 1)]
    val_pos = torch.arange(1412, 8192, 12, device=device)

    with torch.no_grad():
        v0 = [kl_step(vid, val_pos).item() for vid in val_ids]
    print(
        f"  [{args.stage} Step  0] val_math={v0[0]:.5f} | val_other={v0[1]:.5f}",
        flush=True,
    )
    for step in range(32):
        ids = torch.tensor(
            np.array(mixed_arr[train_idx[step] : train_idx[step] + 1], dtype=np.int64),
            device=device,
        )
        positions = torch.randperm(8192 - 1412, device=device)[:512] + 1412
        opt.zero_grad(set_to_none=True)
        sc = kl_step(ids, positions)
        sc.backward()
        torch.nn.utils.clip_grad_norm_(nets.parameters(), 1.0, error_if_nonfinite=True)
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
                f" val_math={vc[0]:.5f} | val_other={vc[1]:.5f}",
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=("fit_less", "fit_micro", "fit_kda", "fit_m0", "eval"), required=True
    )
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
