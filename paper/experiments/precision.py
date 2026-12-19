"""Isolate numerical drift under exact attention with the converted QKV projections."""

import argparse
import json
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

from .check_read import load_pair
from .interventions import dense_far, mixers
from .study import divergences


def verify_transfer(teacher, student):
    def equal(left, right):
        assert torch.equal(left.float(), right.float())

    assert teacher.model.embed_tokens is student.model.embed_tokens
    assert teacher.lm_head is student.lm_head
    equal(teacher.model.norm.weight, student.model.norm.weight)
    for source, block in zip(teacher.model.layers, student.model.layers, strict=True):
        equal(source.input_layernorm.weight, block.input_layernorm.weight)
        equal(source.post_attention_layernorm.weight, block.post_attention_layernorm.weight)
        assert source.mlp is block.mlp
        if hasattr(source, "linear_attn"):
            assert source.linear_attn is block.tmix
            continue
        src, dst = source.self_attn, block.tmix
        q, g = src.q_proj.weight.unflatten(0, (dst.num_heads, -1)).chunk(2, dim=1)
        equal(q.flatten(0, 1), dst.r_proj.weight)
        equal(g.flatten(0, 1), dst.g1.T)
        assert dst.g2.count_nonzero() == dst.g2.size(0) and torch.all(dst.g2.diag() == 1)
        for name in ("k_proj", "v_proj", "o_proj", "q_norm", "k_norm"):
            equal(getattr(src, name).weight, getattr(dst, name).weight)
        assert all(x.count_nonzero() == 0 for x in (dst.x_r, dst.x_k, dst.x_v, dst.x_g))


def reconstruct(layer, q, k, v, pos):
    """Use the measured local attention and reconstruct its complement as in the study."""
    m, w = layer.heavy_hitter_slots, layer.sliding_window_size
    padded = [F.pad(t.transpose(1, 2), (0, 0, m + w, 0)) for t in (k, v)]
    ring = torch.arange(-w, q.size(1), device=q.device)[None]
    local, logz, trace = layer._salience_attention(
        q, *padded, pos, None, None, None, ring,
    )
    idx = pos[0, layer.recurrent_start:]
    if len(idx):
        info = SimpleNamespace(log_z=logz, trace=trace)
        mass, far = dense_far(layer, (None, None, None, q, k, v, info), idx)
        local[:, idx] = torch.lerp(local[:, idx], far, mass.unsqueeze(-1))
    return local


def exact(layer, mode, checks, hidden, v_first=None, **kwargs):
    pos = torch.arange(hidden.size(1), device=hidden.device)[None]
    q = layer.q_norm(layer.r_proj(hidden).unflatten(-1, (layer.num_heads, layer.head_size)))
    shape = (layer.num_kv_heads, layer.head_size)
    k = layer.k_norm(layer.k_proj(hidden).unflatten(-1, shape))
    v = layer.v_proj(hidden).unflatten(-1, shape)
    q, k = apply_rotary_pos_emb(q, k, *layer.rotary(hidden, pos), unsqueeze_dim=2)
    gate = (hidden @ layer.g1).sigmoid() @ layer.g2
    if mode in ("native", "contiguous"):
        q, k = q.transpose(1, 2), k.transpose(1, 2)
        if mode == "contiguous":
            q, k = q.contiguous(), k.contiguous()
        value = F.scaled_dot_product_attention(
            q, k, v.transpose(1, 2), is_causal=True, enable_gqa=True,
        ).transpose(1, 2)
    else:
        value = reconstruct(layer, q, k, v, pos)
        if mode == "rounded":
            value = value.to(gate.dtype)
        if mode == "split":
            # Compare all three reductions on a common layer input at the boundary and later.
            selected = torch.tensor(
                [layer.recurrent_start - 1, layer.recurrent_start, q.size(1) - 1], device=q.device,
            )
            queries = q[:, selected].unflatten(2, (layer.num_kv_heads, layer.kv_groups))
            scores = queries.transpose(1, 2).float().flatten(2, 3) @ k.transpose(1, 2).float().mT
            allowed = (pos <= selected[:, None]).repeat_interleave(layer.kv_groups, 0)
            probs = (scores * layer.attn_scaling).masked_fill(~allowed, -torch.inf).softmax(-1)
            ref = (probs @ v.transpose(1, 2).float()).unflatten(2, (3, layer.kv_groups))
            ref = ref.transpose(1, 2).flatten(2, 3)
            actual = value[:, selected]
            once = (actual.flatten(2) * gate[:, selected].float()).to(gate.dtype)
            twice = actual.to(gate.dtype).flatten(2) * gate[:, selected]
            checks.append(dict(layer=layer.layer_idx,
                               reconstruction_max=(ref - actual).abs().amax(dim=(0, 2, 3)).tolist(),
                               gate_changes=(once != twice).float().mean().item()))
    return layer.o_proj((value.flatten(2) * gate).to(hidden.dtype)), v_first


@contextmanager
def replace_read(student, mode):
    checks = []
    with ExitStack() as stack:
        for layer in mixers(student):
            stack.enter_context(patch.object(layer, "forward", partial(exact, layer, mode, checks)))
        yield checks


@torch.no_grad()
def run(args):
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    teacher, student = load_pair(args, device)
    verify_transfer(teacher, student)
    print(json.dumps(dict(verified=True, converted=len(mixers(student)),
                          attention=teacher.config._attn_implementation)), flush=True)
    if args.layout:
        torch.manual_seed(1234)
        tokens = torch.randint(1, 20000, (1, 1440)).to(device)
        x = teacher.model(input_ids=tokens, use_cache=False).last_hidden_state
        for mode in ("native", "contiguous"):
            with replace_read(student, mode):
                y = student.model(input_ids=tokens, use_cache=False).last_hidden_state
            print(json.dumps(dict(mode=mode, identical=torch.equal(x, y),
                                  max_error=(x - y).abs().max().item())), flush=True)
        return
    ids = torch.from_numpy(np.load(args.data)).long()
    for i in args.indices:
        tokens = ids[i:i + 1, :args.length].to(device)
        x = teacher.model(input_ids=tokens, use_cache=False).last_hidden_state
        for mode in ("native", "split", "rounded"):
            with replace_read(student, mode) as checks:
                y = student.model(input_ids=tokens, use_cache=False).last_hidden_state
            result = divergences(teacher, student, x, y, tokens.roll(-1, dims=1))
            row = dict(index=i, mode=mode, length=args.length, identical=torch.equal(x, y),
                       kl=result["kl"], prefix=result["prefix"], checks=checks)
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("teacher", "student"):
        parser.add_argument(key, type=Path)
    parser.add_argument("data", type=Path, nargs="?")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--layout", action="store_true")
    parser.add_argument("--indices", type=int, nargs="+", default=[1, 9, 25, 0])
    parser.add_argument("--length", type=int, default=2048)
    run(parser.parse_args())
