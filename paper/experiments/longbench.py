"""Greedy generation with compact decoding caches on English LongBench tasks."""

import argparse
import hashlib
import json
import os
import random
import re
import string
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tilelang
import tilelang.language as T
import torch
import torch.multiprocessing as mp
from safetensors.torch import load_file
from transformers import AutoTokenizer

from any2rwkv.tmix.micro_dplr import MicroHeadDPLR

from .check_read import load_pair
from .compact import compact, pack_cache
from .compact import step as compact_step
from .group_data import evictions, global_attention_layers, load_p0_teacher, projections, retain
from .micro_eval import P0DeploymentSpec
from .sample import sequence_digest, verify_p0_fingerprint
from .study import capacities

TASKS = {
    "hotpotqa": "a0005ab2a1bc2ac3a70352dccbf96cccc4e0aac6bb677f6a55180fa51b92ef6f",
    "passage_retrieval_en": "0f34d2955bfc9bd21ccaa3f4c5aa4e41263aaf83d3fb6002ff7118c134f1eabd",
}
P0_QA_TASKS = ("musique", "multifieldqa_en")
P0_QA_MAX_GEN = 32
ALL_LB_TASKS = ("hotpotqa", "qasper", "narrativeqa", "passage_retrieval_en")
MAX_GEN = {"hotpotqa": 32, "qasper": 64, "narrativeqa": 64, "passage_retrieval_en": 16}
MAX_GEN.update(dict.fromkeys(P0_QA_TASKS, P0_QA_MAX_GEN))
SINKS, WINDOW, SLOTS = 4, 1024, 384
CAP = 8192 - SINKS - WINDOW - SLOTS


def encode_lb(tok, task, doc):
    if task == "hotpotqa" or task in P0_QA_TASKS:
        text = (doc["context"] +
                "\n\nAnswer the question using the passages above. Give only the short answer, "
                "without an explanation.\nQuestion: " + doc["input"] + "\nAnswer:")
    elif task == "qasper":
        text = (doc["context"] +
                "\n\nYou are given a scientific article and a question. Answer the question as "
                "concisely as you can, using a single phrase or sentence if possible. If the "
                "question cannot be answered based on the information in the article, write "
                "\"unanswerable\".\nQuestion: " + doc["input"] + "\nAnswer:")
    elif task == "narrativeqa":
        text = (doc["context"] +
                "\n\nYou are given a story, which can be either a novel or a movie script, and a "
                "question. Answer the question as concisely as you can, using a single phrase if "
                "possible. Do not provide any explanation.\nQuestion: "
                + doc["input"] + "\nAnswer:")
    else:
        text = (doc["context"] +
                "\n\nFind the paragraph summarized below. Reply only with Paragraph N, where N "
                "is its number.\nSummary: " + doc["input"] + "\nAnswer:")
    prompt = tok.apply_chat_template([dict(role="user", content=text)], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    return tok.encode(prompt, add_special_tokens=False)


def prepare_p0_qa(tok, data_dir, *, lfm3_tok=None, verify=True):
    """Lock rows with Qwen first. Keep optional LFM3 prompts on the same raw records."""
    items = []
    for task in P0_QA_TASKS:
        filtered = []
        with (Path(data_dir) / f"{task}.jsonl").open() as source:
            for row, doc in enumerate(map(json.loads, source)):
                ids = encode_lb(tok, task, doc)
                if 8192 <= len(ids) <= 32768:
                    filtered.append((row, doc, ids))
        random.Random(20270104).shuffle(filtered)
        seen, selected = set(), []
        split = task.removesuffix("_en") + "_32"
        for row, doc, ids in filtered:
            if doc["context"] in seen:
                continue
            seen.add(doc["context"])
            item = dict(task=task, row=row, cluster_id=f"{task}/{row}", split=split,
                        index=len(selected), context=doc["context"], input=doc["input"],
                        answers=doc["answers"], ids=ids, length=len(ids),
                        digest=sequence_digest(ids))
            if lfm3_tok is not None:
                item["lfm3_ids"] = encode_lb(lfm3_tok, task, doc)
            selected.append(item)
            if len(selected) == 32:
                break
        if verify:
            verify_p0_fingerprint("qwen", split, (r["ids"] for r in selected))
        items.extend(selected)
    return items


def encode(tok, task, doc):
    return encode_lb(tok, task, doc)


def prepare(args):
    tok = AutoTokenizer.from_pretrained(args.teacher)
    with args.out.open("x") as file:
        for task, expected in TASKS.items():
            data = (args.data / f"{task}.jsonl").read_bytes()
            assert hashlib.sha256(data).hexdigest() == expected
            rows = list(enumerate(map(json.loads, data.splitlines())))
            random.Random(20270104).shuffle(rows)
            lengths = []
            for row, doc in rows:
                ids = encode(tok, task, doc)
                if not 8192 <= len(ids) <= 16384:
                    continue
                digest = sequence_digest(ids)
                record = dict(task=task, index=len(lengths), row=row, length=len(ids),
                              digest=digest, ids=ids, answers=doc["answers"])
                print(json.dumps(record), file=file)
                lengths.append(len(ids))
            print(task, len(lengths), min(lengths), np.mean(lengths), max(lengths))


def normalize(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def score(task, response, gold):
    if task == "passage_retrieval_en":
        numbers = re.findall(r"\d+", response)
        return float(numbers == re.findall(r"\d+", gold))
    predicted, answer = normalize(response), normalize(gold)
    overlap = sum((Counter(predicted) & Counter(answer)).values())
    return 2 * overlap / (len(predicted) + len(answer)) if overlap else 0.0


def rescore(args):
    """Check saved responses against reconstructed prompts and the original references."""
    tok = AutoTokenizer.from_pretrained(args.teacher)
    inputs = {}
    with args.data.open() as source:
        for row in map(json.loads, source):
            ids = np.asarray(row.pop("ids"), dtype="<u4")
            assert hashlib.sha256(ids).hexdigest() == row["digest"]
            inputs[row["task"], row["index"]] = row
    counts, truncated, invalid = Counter(), Counter(), Counter()
    with args.out.open() as file:
        for row in map(json.loads, file):
            task, mode = row["task"], row["mode"]
            prompt = inputs[task, row["index"]]
            assert all(row[k] == prompt[k] for k in ("digest", "length", "row"))
            tokens = row["output"]
            response = tok.decode(tokens, skip_special_tokens=True).strip()
            assert row["score"] == max(score(task, response, ref) for ref in prompt["answers"])
            counts[task, mode] += 1
            if len(tokens) == (24 if task == "hotpotqa" else 10):
                truncated[task, mode] += 1
            if task == "passage_retrieval_en" and len(re.findall(r"\d+", response)) != 1:
                invalid[mode] += 1
    print(sum(counts.values()), "verified scores", counts)
    print("At token cap", truncated, "retrieval format errors", invalid)


def greedy(model, ids, stop, limit):
    cache, output = None, []
    for _ in range(limit):
        result = model(input_ids=ids, cache=cache, use_cache=True, logits_to_keep=1)
        cache = result.cache
        ids = result.logits[:, -1].argmax(-1, keepdim=True)
        token = ids.item()
        if token in stop:
            break
        output.append(token)
    return output


@torch.no_grad()
def evaluate(args):
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(args.teacher)
    stop = {tok.eos_token_id, tok.pad_token_id}
    teacher, student = load_pair(args, device)
    args.out.mkdir(parents=True, exist_ok=True)
    budget = None
    with args.data.open() as source, (args.out / f"rank-{rank}.jsonl").open("x") as target:
        for line in source:
            row = json.loads(line)
            if row["index"] >= args.count or row["index"] % world != rank:
                continue
            ids = torch.tensor([row.pop("ids")], device=device)
            answers = row.pop("answers")
            if budget is None:
                budget = capacities(student, ids)
            task = row["task"]
            limit = 24 if task == "hotpotqa" else 10
            for mode in ("original", "slots", "dual", "window", "larger"):
                model = teacher if mode == "original" else student
                policy = nullcontext()
                if mode == "slots":
                    policy = compact(student, "larger", dict(slots=384))
                elif mode in ("larger", "window"):
                    policy = compact(student, mode, budget)
                with policy:
                    tokens = greedy(model, ids, stop, limit)
                answer = tok.decode(tokens, skip_special_tokens=True).strip()
                value = max(score(task, answer, ref) for ref in answers)
                record = dict(**row, mode=mode, output=tokens, score=value)
                print(json.dumps(record, allow_nan=False), file=target, flush=True)


def _compact_readout(net, st, spec, key, value, q, logz, local, valid, *,
                     fast_prefill: bool = False, fast_decode: bool = False, decode=False):
    """Scan each row independently and blend only queries that caused a write."""
    # Fast prefill carries FP32 across slabs. Round once on entry to decode.
    if decode and fast_prefill and "state" in st and st["state"].dtype == torch.float32:
        st["state"] = st["state"].half()
    if decode and fast_decode and not spec.local_only:
        out, state, st["count"] = net.decode_step_fast(
            key, value, q, logz, local, state=st.get("state"), count=st.get("count"),
            count_mode=spec.count_mode, cap=spec.cap, readout_mode=spec.readout_mode,
            linear_scale=spec.linear_scale, valid=valid,
        )
        st["state"] = state.squeeze(0)
        return out
    blocks = local.unflatten(-1, (net.blocks, net.dv))
    if spec.local_only:
        reads = torch.zeros_like(blocks)
        steps = (torch.arange(1, q.size(1) + 1, device=q.device)[None].expand(len(q), -1)
                 if valid is None else valid.cumsum(1))
        counts = steps + (st["count"][:, None] if "count" in st else 0)
    else:
        chunked = fast_prefill and not decode
        scan = net.chunk_prefill_reads if chunked else net.sequential_reads
        reads, state, counts = scan(
            key, value, q, count_mode=spec.count_mode, initial_state=st.get("state"),
            initial_count=st.get("count"), valid=valid,
            state_dtype=torch.float32 if chunked else torch.float16,
        )
        st["state"] = state.squeeze(0)
    st["count"] = counts[:, -1].clone()
    counts = net.format_counts(counts, count_mode=spec.count_mode, clamp_counts=spec.cap)
    if valid is not None and spec.count_mode == "raw":
        counts = counts.clamp_min(1)
    out = net.blend_reads(
        *(x.flatten(0, 1) for x in (q, logz, counts, reads, blocks)),
        readout_mode=spec.readout_mode, linear_scale=spec.linear_scale,
    ).view_as(local)
    return out if valid is None else torch.where(valid[..., None, None], out, local)


@tilelang.jit
def _decode_logz_kernel(width):
    rows = T.dynamic("rows")
    padded = (width + 127) // 128 * 128

    @T.prim_func
    def kernel(
        Scores: T.Tensor((rows, width), "float32"),
        LogZ: T.Tensor((rows,), "float32"),
    ):
        with T.Kernel(rows, threads=128) as row:
            scores = T.alloc_fragment((padded,), "float32")
            maximum = T.alloc_fragment((1,), "float32")
            total = T.alloc_fragment((1,), "float32")
            for j in T.Parallel(padded):
                scores[j] = T.if_then_else(j < width, Scores[row, j], -T.infinity("float32"))
            T.reduce_max(scores, maximum, dim=0)
            for j in T.Parallel(padded):
                scores[j] = T.exp(scores[j] - maximum[0])
            T.reduce_sum(scores, total, dim=0)
            for _ in T.Parallel(1):
                LogZ[row] = maximum[0] + T.log(total[0])

    return kernel


def blockwise_decode_step(net, st, q, k, v, *, cap=None, spec=None,
                          fast_prefill: bool = False, fast_decode: bool = False):
    """Advance a batch, including rows that have not yet filled their bank."""
    evicted = []
    partial = st.get("mixed", False)
    local, scores = compact_step(st["geom"], q, k, v, st["cache"], evicted, partial=partial)
    if net is None:
        return local
    if spec is None:
        spec = P0DeploymentSpec("qwen", "rwkv384", cap=cap)
    # Keep the reduction width and float4 alignment independent of the row's
    # batch index, including the 1443-slot cache.
    rows = scores.flatten(0, 2)
    if fast_decode and not spec.local_only and rows.is_cuda:
        logz = rows.new_empty(len(rows))
        with torch.cuda.device(rows.device):
            _decode_logz_kernel(rows.size(1))(rows.contiguous(), logz)
    else:
        cols, extra = -rows.size(1) % 4, max(0, 32 - len(rows))
        aligned = (torch.nn.functional.pad(rows, (0, cols, 0, extra), value=-torch.inf)
                   if cols or extra else rows)
        logz = aligned.logsumexp(-1)[:len(rows)]
    logz = logz.view(len(q), 1, -1)
    valid = (st["cache"][0][:, None] > st["cache"][1].size(2)) if partial else None
    if len(q) == 1:
        evicted = [x.unsqueeze(0) for x in evicted]
    return _compact_readout(net, st, spec, *evicted, q, logz, local, valid, decode=True,
                            fast_prefill=fast_prefill, fast_decode=fast_decode)


def compact_blockwise_forward(layer, net, slots, cap, layer_states, *,
                              hidden_states, position_embeddings, spec=None,
                              fast_prefill: bool = False, fast_decode: bool = False,
                              fast_salience: bool = False, **kwargs):
    idx = layer.layer_idx
    batch, length = hidden_states.shape[:2]
    cache = kwargs.get("cache", kwargs.get("past_key_values"))
    layer_state = layer_states.get(idx, {})
    st = layer_state if batch == 1 else layer_state.get("batch", {})
    # Patched global layers never append HF KV. The cache object identifies a
    # request even when its reported sequence length stays zero across slabs.
    if (st.get("batch_size") != batch or cache is not st.get("request")
            or (cache is None and ("cache" in kwargs or "past_key_values" in kwargs))):
        st = dict(request=cache, batch_size=batch)
        layer_states[idx] = st if batch == 1 else {"batch": st}

    mask = kwargs.get("attention_mask")
    positions = kwargs.get("position_ids")
    if isinstance(mask, torch.Tensor) and mask.ndim == 2:
        mask = mask[:, -length:].bool().expand(batch, -1)
    elif (isinstance(mask, torch.Tensor) and mask.ndim == 4 and length > 1
          and "cache" not in st):
        # The final causal row exposes all valid prompt keys, including when
        # an entire leading slab is padding and every position ID is zero.
        mask = mask[:, 0, -1, -length:].expand(batch, -1)
        if mask.dtype != torch.bool:
            mask = mask == 0
        if positions is not None:
            mask = mask & (positions >= 0)
    elif length > 1 and positions is not None and positions.size(0) == batch and batch > 1:
        # HF left padding repeats position zero. Only the last position and
        # the previous valid-token count are needed, including on continuation.
        cursor = st["cache"][0] if "cache" in st else 0
        lengths = positions[:, -1] + 1 - cursor
        mask = torch.arange(length, device=positions.device) >= length - lengths[:, None]
    else:
        mask = None
    q, k, v, gate = projections(layer, hidden_states, position_embeddings)
    out = _compact_stream(net, slots, cap, spec, st, q, k, v, mask=mask,
                          fast_prefill=fast_prefill, fast_decode=fast_decode,
                          fast_salience=fast_salience)
    return layer.o_proj((out * gate.float()).flatten(2).to(hidden_states)), None


def _compact_stream(net, slots, cap, spec, st, q, k, v, mask=None, *,
                    fast_prefill: bool = False, fast_decode: bool = False,
                    fast_salience: bool = False):
    previous = st.get("cache")
    capacity = slots + WINDOW + SINKS
    seen = st.get("seen", 0 if previous is None else capacity)
    st["seen"] = seen + q.size(1)
    st["mixed"] = st.get("mixed", False) or (mask is not None)
    if q.size(1) == 1 and mask is None and seen >= capacity:
        return blockwise_decode_step(net, st, q, k, v, cap=cap, spec=spec,
                                     fast_prefill=fast_prefill, fast_decode=fast_decode)

    local, logz, trace, geom, start = retain(
        q, k, v, slots=slots, window=WINDOW, sinks=SINKS, cache=previous, mask=mask,
        fast=fast_salience,
    )
    # Physical input length bounds the cursor from above even with left padding.
    start = max(start, capacity - seen)
    if net is not None and q.size(1) > start:
        if spec is None:
            spec = P0DeploymentSpec("qwen", "rwkv384", cap=cap)
        if spec.local_only:
            key = value = None
            valid = trace.writes[:, 0, start:] >= 0
        else:
            key, value, valid = evictions(
                k, v, trace, start, cache=previous, slots=slots, window=WINDOW, sinks=SINKS,
                return_batched=True,
            )
        local[:, start:] = _compact_readout(
            net, st, spec, key, value, q[:, start:], logz[:, start:], local[:, start:],
            valid if st["mixed"] else None, decode=q.size(1) == 1,
            fast_prefill=fast_prefill, fast_decode=fast_decode,
        )
    st["geom"] = geom
    st["cache"] = pack_cache(
        geom, k.transpose(1, 2), v.transpose(1, 2), trace, previous=previous,
        lengths=None if mask is None else mask.sum(1),
    )
    return local


@contextmanager
def compact_policy(model, spec, nets, *, gqa_layers=None,
                   fast_prefill: bool = False, fast_decode: bool = False,
                   fast_salience: bool = False):
    """Keep compact KV and recurrent states private to each generation request."""
    layer_states = {}
    with ExitStack() as stack:
        stack.callback(layer_states.clear)
        if spec.arm != "teacher":
            for i in global_attention_layers(model) if gqa_layers is None else gqa_layers:
                layer = model.model.layers[i].self_attn
                net = None if spec.arm in ("kv384", "kv415") else nets[i]
                if fast_decode and net is not None and not spec.local_only:
                    net.prepare_decode_cache()
                fn = partial(compact_blockwise_forward, layer, net, spec.slots, spec.cap,
                             layer_states, spec=spec, fast_prefill=fast_prefill,
                             fast_decode=fast_decode, fast_salience=fast_salience)
                stack.enter_context(patch.object(layer, "forward", fn))
        yield layer_states


def prefill_compact(model, ids, positions, *, prefill_chunk=None, attention_mask=None):
    """Run all prompt slabs in the same policy context, at absolute positions."""
    chunk = ids.size(1) if prefill_chunk is None else prefill_chunk
    if chunk < 1:
        raise ValueError("prefill_chunk must be positive")
    kwargs = {} if attention_mask is None else dict(attention_mask=attention_mask)
    for lo in range(0, ids.size(1), chunk):
        hi = min(lo + chunk, ids.size(1))
        result = model(input_ids=ids[:, lo:hi], position_ids=positions[:, lo:hi],
                       use_cache=True, logits_to_keep=1, **kwargs)
        kwargs["cache"] = result.cache
    return result


@torch.no_grad()
def greedy_compact(model, gqa_layers, nets, ids, stop, limit, *, mode, spec=None,
                   prefill_chunk: int | None = None, fast_prefill: bool = False,
                   fast_decode: bool = False, fast_salience: bool = False):
    """Run the legacy modes or a frozen P0 deployment through compact prefill and decode."""
    if spec is None:
        family = "lfm3" if model.config.get_text_config().model_type == "lfm3" else "qwen"
        arm = {"original": "teacher", "keep-384": "kv384", "keep-415": "kv415",
               "micro-ortho": "rwkv384", "micro-ortho-clamp": "rwkv384",
               "scale415": "scale415_fit", "linear": "rwkv384", "decoupled": "rwkv384",
               "zero_read": "zero_read_384"}.get(mode, mode)
        options = {}
        if mode == "micro-ortho-clamp":
            options["cap"] = CAP
        if mode == "linear":
            options["readout_mode"] = "linear"
        if mode == "decoupled":
            options["decoupled_gate"] = True
        spec = P0DeploymentSpec.for_arm(family, arm, **options)
    with compact_policy(model, spec, nets, gqa_layers=gqa_layers,
                        fast_prefill=fast_prefill, fast_decode=fast_decode,
                        fast_salience=fast_salience):
        prompt_len = ids.size(1)
        pos = torch.arange(prompt_len, device=ids.device)[None]
        res = prefill_compact(model, ids, pos, prefill_chunk=prefill_chunk)
        cache = res.cache
        nxt = res.logits[:, -1].argmax(-1, keepdim=True)
        output = []
        for step_idx in range(limit):
            tok_id = nxt.item()
            if tok_id in stop:
                break
            output.append(tok_id)
            if step_idx + 1 == limit:
                break
            step_pos = torch.tensor([[prompt_len + step_idx]], device=ids.device)
            res = model(input_ids=nxt, cache=cache, position_ids=step_pos,
                        use_cache=True, logits_to_keep=1)
            cache = res.cache
            nxt = res.logits[:, -1].argmax(-1, keepdim=True)
    return output


@torch.no_grad()
def _lb_worker(rank, devices, args, items, shards):
    device = torch.device("cuda", devices[rank])
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(args.teacher)
    stop = {tok.eos_token_id, tok.pad_token_id}
    model = load_p0_teacher(args.teacher, device)
    cfg = model.config.get_text_config()
    gqa_layers = global_attention_layers(model)
    nets = {}
    for i in gqa_layers:
        net = MicroHeadDPLR(groups=cfg.num_key_value_heads, heads=cfg.num_attention_heads,
                            width=cfg.head_dim, blocks=cfg.head_dim // 64, gamma_cap=1.0)
        net.load_state_dict(load_file(args.ckpt_dir / f"{i}.safetensors"))
        nets[i] = net.requires_grad_(False).eval().to(device)
    modes = ("original", "keep-384", "keep-415", "micro-ortho", "micro-ortho-clamp")
    rows = []
    my_items = items[rank::len(devices)]
    for k, item in enumerate(my_items):
        ids = torch.tensor([item["ids"]], dtype=torch.long, device=device)
        task = item["task"]
        limit = MAX_GEN[task]
        for mode in modes:
            tokens = greedy_compact(model, gqa_layers, nets, ids, stop, limit, mode=mode)
            resp = tok.decode(tokens, skip_special_tokens=True).strip()
            val = max(score(task, resp, ref) for ref in item["answers"])
            rows.append(dict(
                task=task, index=item["index"], row=item["row"], length=item["length"],
                mode=mode, score=float(val), response=resp, truncated=len(tokens) == limit,
            ))
        if (k + 1) % 20 == 0 or k + 1 == len(my_items):
            print(f"[LB rank {rank}] {k + 1}/{len(my_items)} done", flush=True)
        torch.cuda.empty_cache()
    shards[rank] = rows


def summarize_lb(rows, modes):
    def agg(sub):
        if not sub:
            return None
        out = dict(n=len(sub) // len(modes))
        for m in modes:
            vals = [r["score"] for r in sub if r["mode"] == m]
            out[m] = float(np.mean(vals)) if vals else None
        return out

    tasks = sorted({r["task"] for r in rows})
    summary = {"by_task": {}, "buckets": {}}
    for t in tasks:
        t_rows = [r for r in rows if r["task"] == t]
        summary["by_task"][t] = {
            "all": agg(t_rows),
            "lt8k": agg([r for r in t_rows if r["length"] < 8192]),
            "8k_16k": agg([r for r in t_rows if 8192 <= r["length"] < 16384]),
            "gt16k": agg([r for r in t_rows if r["length"] >= 16384]),
        }
    summary["truncated"] = {
        m: sum(r.get("truncated", False) for r in rows if r["mode"] == m) for m in modes
    }
    qa_tasks = [t for t in ("hotpotqa", "qasper", "narrativeqa", *P0_QA_TASKS) if t in tasks]
    for bname, pred in (
        ("all", lambda x: True),
        ("ge8k", lambda x: x >= 8192),
        ("8k_16k", lambda x: 8192 <= x < 16384),
        ("gt16k", lambda x: x >= 16384),
    ):
        qa_sub = [r for r in rows if r["task"] in qa_tasks and pred(r["length"])]
        ret_sub = [r for r in rows if r["task"] == "passage_retrieval_en" and pred(r["length"])]
        # Macro average over QA tasks present in bucket + micro average
        macro_qa = {}
        for m in modes:
            per_t = []
            for t in qa_tasks:
                vals = [r["score"] for r in qa_sub if r["task"] == t and r["mode"] == m]
                if vals:
                    per_t.append(float(np.mean(vals)))
            macro_qa[m] = float(np.mean(per_t)) if per_t else None
        summary["buckets"][bname] = dict(
            qa_micro=agg(qa_sub),
            qa_macro=macro_qa,
            retrieval=agg(ret_sub),
        )
    return summary


def run_blockwise_lb(args):
    tok = AutoTokenizer.from_pretrained(args.teacher)
    items = []
    for task in args.tasks.split(","):
        raw_rows = [json.loads(line) for line in (args.data / f"{task}.jsonl").open()]
        kept = []
        for idx, doc in enumerate(raw_rows):
            ids = encode_lb(tok, task, doc)
            if len(ids) <= SINKS + WINDOW + 415 or len(ids) > args.max_len:
                continue
            kept.append(dict(task=task, index=len(kept), row=idx, length=len(ids),
                             ids=ids, answers=doc["answers"]))
        if args.max_per_task and len(kept) > args.max_per_task:
            rng = random.Random(20270104)
            rng.shuffle(kept)
            kept = kept[:args.max_per_task]
        print(f"Prepared {task}: {len(kept)} examples (max_len={args.max_len})", flush=True)
        items.extend(kept)
    visible = torch.cuda.device_count()
    n_gpus = min(args.gpus or visible, visible)
    devices = tuple(range(n_gpus))
    with mp.get_context("spawn").Manager() as mgr:
        shards = mgr.dict()
        mp.spawn(_lb_worker, args=(devices, args, items, shards), nprocs=n_gpus)
        rows = [r for rank in range(n_gpus) for r in shards[rank]]
    modes = ("original", "keep-384", "keep-415", "micro-ortho", "micro-ortho-clamp")
    result = dict(
        model=args.teacher.name, ckpt_dir=str(args.ckpt_dir), max_len=args.max_len,
        tasks=args.tasks.split(","), summary=summarize_lb(rows, modes), rows=rows,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Saved", args.out, flush=True)
    print(json.dumps(result["summary"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("teacher", "data", "out"):
        parser.add_argument(name, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--student", type=Path)
    mode.add_argument("--rescore", action="store_true")
    mode.add_argument("--blockwise", action="store_true")
    parser.add_argument("--ckpt-dir", type=Path)
    parser.add_argument("--tasks", default=",".join(ALL_LB_TASKS))
    parser.add_argument("--max-len", type=int, default=32768)
    parser.add_argument("--max-per-task", type=int, default=0)
    parser.add_argument("--gpus", type=int, default=None)
    parser.add_argument("--count", type=int, default=128)
    args = parser.parse_args()
    if args.blockwise:
        run_blockwise_lb(args)
    elif args.rescore:
        rescore(args)
    elif args.student:
        evaluate(args)
    else:
        prepare(args)
