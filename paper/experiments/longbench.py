"""Greedy generation with real decoding caches on two English LongBench tasks."""

import argparse
import hashlib
import json
import os
import random
import re
import string
from collections import Counter
from contextlib import ExitStack, nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.multiprocessing as mp
from safetensors.torch import load_file
from transformers import AutoTokenizer

from any2rwkv.tmix.micro_dplr import MicroHeadDPLR

from .check_read import load_pair, load_teacher
from .compact import compact, pack_cache
from .compact import step as compact_step
from .group_data import evictions, projections, retain
from .study import capacities

TASKS = {
    "hotpotqa": "a0005ab2a1bc2ac3a70352dccbf96cccc4e0aac6bb677f6a55180fa51b92ef6f",
    "passage_retrieval_en": "0f34d2955bfc9bd21ccaa3f4c5aa4e41263aaf83d3fb6002ff7118c134f1eabd",
}
ALL_LB_TASKS = ("hotpotqa", "qasper", "narrativeqa", "passage_retrieval_en")
MAX_GEN = {"hotpotqa": 32, "qasper": 64, "narrativeqa": 64, "passage_retrieval_en": 16}
SINKS, WINDOW, SLOTS, CAP = 4, 1024, 384, 6780


def encode_lb(tok, task, doc):
    if task == "hotpotqa":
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


def encode(tok, task, doc):
    if task == "hotpotqa":
        text = (doc["context"] +
                "\n\nAnswer the question using the passages above. Give only the short answer, "
                "without an explanation.\nQuestion: " + doc["input"] + "\nAnswer:")
    else:
        text = (doc["context"] +
                "\n\nFind the paragraph summarized below. Reply only with Paragraph N, where N "
                "is its number.\nSummary: " + doc["input"] + "\nAnswer:")
    prompt = tok.apply_chat_template([dict(role="user", content=text)], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    return tok.encode(prompt, add_special_tokens=False)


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
                digest = hashlib.sha256(np.asarray(ids, dtype="<u4").tobytes()).hexdigest()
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


def blockwise_decode_step(net, st, q, k, v, *, cap=None):
    """Exact single-token compact cache + FP16 Blockwise RWKV-7 decode step."""
    from .run_supplemental_suite import update_micro

    keys, values = st["keys"], st["values"]
    priority, cursor = st["priority"], st["cursor"]
    start = SINKS + WINDOW + SLOTS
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
    query = q.reshape(len(q) * net.groups, net.heads // net.groups, net.width)
    scores = torch.bmm(query.float(), keys.flatten(0, 1).float().mT) * net.width**-0.5
    delta = scores[..., :SINKS + WINDOW].softmax(-1)[..., SINKS:].sum(1)
    priority[..., :WINDOW].add_(delta.view_as(priority[..., :WINDOW])).scatter_(2, slot, 0.0)
    cursor.add_(1)
    probs = scores.softmax(-1)
    local = torch.bmm(probs, values.flatten(0, 1).float()).reshape(len(q), net.heads, net.width)
    logz = scores.logsumexp(-1).view(len(q), net.heads)
    counts = (cursor - start).clamp_min(1)
    if cap is not None:
        counts = counts.clamp_max(cap)
    return update_micro(net, st["state"], *outgoing, q[:, 0], logz, local, counts)[:, None]


def compact_blockwise_forward(layer, net, slots, cap, layer_states, *,
                              hidden_states, position_embeddings, **kwargs):
    q, k, v, gate = projections(layer, hidden_states, position_embeddings)
    idx = layer.layer_idx
    if idx not in layer_states:
        local, logz, trace, geom, start = retain(q, k, v, slots=slots, window=WINDOW, sinks=SINKS)
        cursor, keys, values, priority = pack_cache(
            geom, k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous(), trace,
        )
        state_5d = None
        if net is not None:
            if q.size(1) > start:
                key_ev, val_ev = evictions(k, v, trace, start)
                tail, st_fp16 = net.sequential_blend(
                    key_ev, val_ev, q[0, start:], logz[0, start:], local[0, start:],
                    state_dtype=torch.float16, clamp_counts=cap,
                )
                local[0, start:] = tail
                state_5d = st_fp16.unflatten(0, (net.groups, net.blocks)).unsqueeze(0).contiguous()
            else:
                state_5d = torch.zeros(1, net.groups, net.blocks, net.rank, net.dv,
                                       dtype=torch.float16, device=q.device)
        layer_states[idx] = dict(geom=geom, cursor=cursor, keys=keys, values=values,
                                 priority=priority, state=state_5d)
        out = local
    else:
        st = layer_states[idx]
        if net is None:
            out, _ = compact_step(st["geom"], q, k, v,
                                  (st["cursor"], st["keys"], st["values"], st["priority"]))
        else:
            out = blockwise_decode_step(net, st, q, k, v, cap=cap)
    return layer.o_proj((out * gate.float()).flatten(2).to(hidden_states)), None


@torch.no_grad()
def greedy_compact(model, gqa_layers, nets, ids, stop, limit, *, mode):
    """Run compact prefill + decode for original / keep-384 / keep-415 / blockwise modes."""
    layer_states = {}
    slots = 415 if mode == "keep-415" else SLOTS
    cap = CAP if mode == "micro-ortho-clamp" else None
    use_net = mode in ("micro-ortho", "micro-ortho-clamp")
    with ExitStack() as stack:
        if mode != "original":
            for i in gqa_layers:
                layer = model.model.layers[i].self_attn
                net = nets[i] if use_net else None
                fn = partial(compact_blockwise_forward, layer, net, slots, cap, layer_states)
                stack.enter_context(patch.object(layer, "forward", fn))
        prompt_len = ids.size(1)
        pos = torch.arange(prompt_len, device=ids.device)[None]
        res = model(input_ids=ids, position_ids=pos, use_cache=True, logits_to_keep=1)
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
    layer_states.clear()
    return output


@torch.no_grad()
def _lb_worker(rank, devices, args, items, shards):
    device = torch.device("cuda", devices[rank])
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(args.teacher)
    stop = {tok.eos_token_id, tok.pad_token_id}
    model = load_teacher(args.teacher, device).requires_grad_(False).eval()
    cfg = model.config.get_text_config()
    gqa_layers = [i for i, t in enumerate(cfg.layer_types) if t == "full_attention"]
    nets = {}
    for i in gqa_layers:
        net = MicroHeadDPLR(groups=cfg.num_key_value_heads, heads=cfg.num_attention_heads,
                            width=cfg.head_dim, gamma_cap=1.0)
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
                mode=mode, score=float(val), response=resp,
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
    qa_tasks = [t for t in ("hotpotqa", "qasper", "narrativeqa") if t in tasks]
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
