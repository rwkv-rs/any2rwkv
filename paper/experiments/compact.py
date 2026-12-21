"""Compact cache for the two exact policies, starting from a full prefill."""

from contextlib import ExitStack, contextmanager
from functools import partial
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

from any2rwkv.tmix.base import _gather_heads

from .interventions import mixers


def fill(layer, q, k, v, pos):
    """Build the public cache payload without storing any delayed-write controls."""
    s, w, m = layer.attention_sink_size, layer.sliding_window_size, layer.heavy_hitter_slots
    length = k.size(1)
    assert length >= s + w + m
    keys, values = (x.transpose(1, 2) for x in (k, v))
    if m:
        ring = torch.arange(-w, length, device=k.device)[None]
        local, _, trace = layer._salience_attention(
            q, F.pad(keys, (0, 0, m + w, 0)), F.pad(values, (0, 0, m + w, 0)),
            pos, None, None, None, ring,
        )
    else:
        local, _ = layer._local_attention(q, k, v, pos, None, None)
        trace = None
    return local, pack_cache(layer, keys, values, trace)


def pack_cache(layer, keys, values, trace):
    s, w, m = layer.attention_sink_size, layer.sliding_window_size, layer.heavy_hitter_slots
    length = keys.size(2)
    if m:
        priority = torch.cat((trace.win_sal, trace.scores), -1)
        top = trace.final - m - w
    else:
        priority = keys.new_empty(0)
    slot = torch.arange(w, device=keys.device)
    recent = length - 1 - (length - 1 - slot) % w

    def pack(x):
        groups = [x[:, :, :s], x[:, :, recent]]
        if m:
            groups.append(_gather_heads(x, top))
        return torch.cat(groups, 2)

    cursor = torch.full((len(keys),), length, dtype=torch.long, device=keys.device)
    return cursor, pack(keys), pack(values), priority


def step(layer, q, k, v, state, evicted=None):
    """Advance independent ring cursors, preserving [G,1,D] evictions for batch one."""
    cursor, keys, values, priority = state
    s, w, m = layer.attention_sink_size, layer.sliding_window_size, layer.heavy_hitter_slots
    slot = (cursor % w)[:, None, None].expand(-1, layer.num_kv_heads, 1)
    ring = (slot + s).unsqueeze(-1).expand_as(k.transpose(1, 2))
    if m:
        minimum, index = priority[..., w:].min(-1, keepdim=True)
        incoming = priority.gather(2, slot)
        keep = incoming > minimum
        priority.scatter_(2, index + w, torch.where(keep, incoming, minimum))
        target = (index + w + s).unsqueeze(-1).expand(-1, -1, -1, layer.head_size)
        for bank in (keys, values):
            old = bank.gather(2, target)
            new = bank.gather(2, ring)
            if evicted is not None:
                evicted.append(torch.where(keep.unsqueeze(-1), old, new).squeeze(0))
            bank.scatter_(2, target, torch.where(keep.unsqueeze(-1), new, old))
    keys.scatter_(2, ring, k.transpose(1, 2))
    values.scatter_(2, ring, v.transpose(1, 2))
    query = q[:, 0].unflatten(1, (layer.num_kv_heads, layer.kv_groups))
    scores = (query.float() @ keys.float().mT) * layer.attn_scaling
    if m:
        delta = scores[..., :s + w].softmax(-1)[..., s:].sum(2)
        priority[..., :w].add_(delta).scatter_(2, slot, 0)
    cursor.add_(1)
    return (scores.softmax(-1) @ values.float()).flatten(1, 2).unsqueeze(1), scores


def forward(layer, hidden, v_first=None, *, cache, **kwargs):
    state = cache.swa_states.get(layer.layer_idx)
    if state is None:
        pos = torch.arange(hidden.size(1), device=hidden.device)[None]
    else:
        assert hidden.size(1) == 1
        pos = state[0][:, None]
    assert len(hidden) == 1
    kv_shape = (layer.num_kv_heads, layer.head_size)
    q = layer.r_proj(hidden.to(layer.r_proj.weight)).unflatten(-1, (layer.num_heads, kv_shape[1]))
    k = layer.k_proj(hidden.to(layer.k_proj.weight)).unflatten(-1, kv_shape)
    v = layer.v_proj(hidden.to(layer.v_proj.weight)).unflatten(-1, kv_shape)
    q, k = apply_rotary_pos_emb(
        layer.q_norm(q), layer.k_norm(k), *layer.rotary(hidden, pos), unsqueeze_dim=2,
    )
    gate = (hidden.to(layer.g1) @ layer.g1).sigmoid() @ layer.g2
    if state is None:
        local, state = fill(layer, q, k, v, pos)
        cache.swa_states[layer.layer_idx] = state
    else:
        local, _ = step(layer, q, k, v, state)
    out = layer.o_proj((local.flatten(-2) * gate.float()).to(layer.o_proj.weight))
    return out, v_first


@contextmanager
def compact(student, mode, budget):
    with ExitStack() as stack:
        for layer in mixers(student):
            assert all(int(x.count_nonzero()) == 0 for x in (
                layer.x_r, layer.x_k, layer.x_v, layer.x_g,
            ))
            slots = budget["slots"] if mode == "larger" else 0
            window = layer.sliding_window_size if slots else budget["window"]
            stack.enter_context(patch.object(layer, "heavy_hitter_slots", slots))
            stack.enter_context(patch.object(layer, "sliding_window_size", window))
            stack.enter_context(patch.object(layer, "forward", partial(forward, layer)))
        yield
