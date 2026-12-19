"""Paired end-to-end evaluation with one BF16 matrix per GQA group or exact keys alone."""

import argparse
import json
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file

from .check_read import load_teacher
from .compact import pack_cache, step
from .group_data import evictions, projections, retain
from .grouped import GroupedState
from .grouped import step as update
from .study import divergences


def prefill(q, k, v, net, slots=384, window=1024, sinks=4):
    local, logz, trace, layer, start = retain(q, k, v, slots, window, sinks)
    assert q.size(0) == 1 and q.size(1) > start
    cache = pack_cache(layer, k.transpose(1, 2), v.transpose(1, 2), trace)
    if net is not None:
        key, value = evictions(k, v, trace, start)
        query = q[0, start:]
        read, state = net.sequential(key, value, query)
        counts = torch.arange(1, len(query) + 1, device=q.device)
        mass = net.gain * net.logits(query, logz[0, start:], counts).sigmoid()
        local[0, start:] = torch.lerp(local[0, start:], read, mass[..., None])
        cache = (*cache, state)
    return local, cache, layer


def decode(layer, q, k, v, cache, net):
    """Advance a saturated cache by one token. Count evictions from the existing cursor."""
    outgoing = []
    local, scores = step(layer, q, k, v, cache[:4], outgoing)
    key, value = outgoing
    u, beta, decay = net.writes(key)
    state = update(cache[-1], u[:, 0], value[:, 0].float(), beta[:, 0], decay[:, 0], net.erase)
    read = (net.reads(q[0])[:, 0] @ state.float()).flatten(0, 1)
    counts = cache[0] - (layer.attention_sink_size + layer.sliding_window_size
                         + layer.heavy_hitter_slots)
    logz = scores.logsumexp(-1).flatten(1)
    mass = net.gain * net.logits(q[0], logz, counts).sigmoid()
    return torch.lerp(local, read, mass[..., None]), (*cache[:4], state)


def evaluate_layer(layer, net, slots, window, budgets, *, hidden_states, position_embeddings,
                   **kwargs):
    q, k, v, gate = projections(layer, hidden_states, position_embeddings)
    read, cache, _ = prefill(q, k, v, net, slots=slots, window=window)
    assert all(t.nbytes == t.untyped_storage().nbytes() for t in cache)
    budgets.append(sum(t.nbytes for t in cache))
    return layer.o_proj((read * gate.float()).flatten(2).to(hidden_states)), None


@torch.no_grad()
def run(args):
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = load_teacher(args.teacher, device)
    layers = [block.self_attn for block in model.model.layers if hasattr(block, "self_attn")]
    ids = torch.from_numpy(np.load(args.data)).long()
    for i in args.indices:
        tokens = ids[i:i + 1].to(device)
        x = model.model(input_ids=tokens, use_cache=False).last_hidden_state
        for mode in args.modes:
            slots = int(mode[5:]) if mode.startswith("keep-") else 384
            window = 1056 if mode == "extend" else 1024
            budgets = []
            with ExitStack() as stack:
                for layer in layers:
                    net = None
                    if mode.startswith(("signed", "additive")):
                        net = GroupedState(erase=mode.startswith("signed"))
                        path = args.fits / mode / f"{layer.layer_idx}.safetensors"
                        net.load_state_dict(load_file(path))
                        net.to(device)
                    fn = partial(evaluate_layer, layer, net, slots, window, budgets)
                    stack.enter_context(patch.object(layer, "forward", fn))
                y = model.model(input_ids=tokens, use_cache=False).last_hidden_state
            assert len(budgets) == 6 and len(set(budgets)) == 1
            scores = divergences(model, model, x, y, tokens.roll(-1, dims=1))
            row = dict(index=i, mode=mode, per_layer=budgets[0], **scores)
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("teacher", "fits", "data"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--indices", type=int, nargs="+", required=True)
    parser.add_argument("--modes", nargs="+", default=[
        "keep-384", "keep-415", "keep-416", "keep-417", "extend", "signed", "additive",
    ])
    run(parser.parse_args())
