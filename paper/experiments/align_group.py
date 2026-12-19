"""End-to-end logit alignment of six shared states with a frozen native 2B model."""

import argparse
import hashlib
import json
import time
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .check_read import load_teacher
from .group_data import evictions, projections, retain
from .grouped import GroupedState
from .sample import packed_rows


def grouped_layer(layer, net, *, hidden_states, position_embeddings, **kwargs):
    q, k, v, gate = projections(layer, hidden_states, position_embeddings)
    local, logz, trace, _, start = retain(q, k, v)
    query = q[0, start:]
    key, value = evictions(k, v, trace, start)
    read = net.parallel(key, value, query)
    counts = torch.arange(1, len(query) + 1, device=query.device)
    mass = net.gain * net.logits(query, logz[0, start:], counts).sigmoid()
    tail = torch.lerp(local[0, start:], read, mass[..., None])
    combined = torch.cat((local[0, :start], tail), 0)
    return layer.o_proj((combined * gate.float()).flatten(2).to(hidden_states)), None


def loss(model, nets, tokens, positions):
    with torch.no_grad():
        x = model.model(input_ids=tokens, use_cache=False).last_hidden_state[0, positions]
        p = model.lm_head(x).float().log_softmax(-1)
    with ExitStack() as stack:
        for index, net in nets.items():
            layer = model.model.layers[int(index)].self_attn
            stack.enter_context(patch.object(layer, "forward", partial(grouped_layer, layer, net)))
        y = model.model(input_ids=tokens, use_cache=False).last_hidden_state[0, positions]
    q = model.lm_head(y).float().log_softmax(-1)
    return (p.exp() * (p - q)).sum(-1).mean()


def align(args):
    device = torch.device(args.device)
    torch.manual_seed(20270105)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = load_teacher(args.teacher, device).requires_grad_(False)
    nets = torch.nn.ModuleDict()
    for i in range(3, 24, 4):
        net = GroupedState()
        net.load_state_dict(load_file(args.initial / f"{i}.safetensors"))
        nets[str(i)] = net.to(device)
    opt = torch.optim.AdamW(nets.parameters(), lr=0.0005, weight_decay=0.1)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=0.00005)
    args.out.mkdir(parents=True)
    rng = np.random.default_rng(20270105)
    start = time.monotonic()

    def sample(split, count):
        path = args.train_file if split == "train" and args.train_file else args.tokens
        for row, ids in packed_rows(path, split, count, rng):
            meta = dict(split=split, row=row, sha256=hashlib.sha256(ids).hexdigest())
            yield meta, torch.tensor(ids[None].astype(np.int64), device=device)

    val = list(sample("val", 2))
    train = sample("train", args.steps)

    def emit(meta, step, score, **kw):
        result = dict(**meta, step=step, kl=score.item(), seconds=time.monotonic() - start, **kw)
        print(json.dumps(result, allow_nan=False), flush=True)

    for step in range(args.steps + 1):
        if step in (0, args.steps):
            with torch.no_grad():
                for meta, ids in val:
                    pos = torch.arange(1412, 8192, 12, device=device)
                    emit(meta, step, loss(model, nets, ids, pos))
        if step == args.steps:
            break
        meta, ids = next(train)
        positions = torch.randperm(8192 - 1412, device=device)[:512] + 1412
        opt.zero_grad(set_to_none=True)
        score = loss(model, nets, ids, positions)
        score.backward()
        norm = torch.nn.utils.clip_grad_norm_(nets.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        emit(meta, step, score, norm=norm.item())
    for name, net in nets.items():
        save_file(net.state_dict(), args.out / f"{name}.safetensors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("teacher", "initial", "tokens", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--train-file", type=Path)
    align(parser.parse_args())
