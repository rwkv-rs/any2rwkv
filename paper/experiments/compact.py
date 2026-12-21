"""Compact cache for the two exact policies."""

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


def gather_history(x, indices, previous, cursor, slots, window, sinks):
    """Resolve [old salient | chronological ring | slab] without copying the slab."""
    current = indices - slots - window
    result = _gather_heads(x, current.clamp_min(0))
    if previous is not None:
        physical = torch.where(
            indices < slots, sinks + window + indices,
            sinks + (cursor[:, None, None] + current) % window,
        )
        old = _gather_heads(previous, physical.clamp_min(0))
        result = torch.where((current < 0)[..., None], old, result)
    return result.masked_fill((indices < 0)[..., None], 0)


def pack_cache(layer, keys, values, trace, *, previous=None, lengths=None):
    """Pack [sinks | physical ring | salient bank] at each row's final cursor."""
    s, w, m = layer.attention_sink_size, layer.sliding_window_size, layer.heavy_hitter_slots
    order = getattr(trace, "order", None)
    if lengths is None and order is not None:
        lengths = trace.valid.sum(1)
    start = keys.new_zeros(len(keys), dtype=torch.long) if previous is None else previous[0]
    cursor = start + (keys.size(2) if lengths is None else lengths)
    end = cursor[:, None]
    sink = torch.arange(s, device=keys.device)
    slot = torch.arange(w, device=keys.device)
    recent = end - 1 - (end - 1 - slot) % w
    offset = torch.cat((sink.expand(len(keys), -1), recent), 1) - start[:, None]
    if order is not None:
        offset = torch.where(offset < 0, offset, order.gather(1, offset.clamp(0, keys.size(2) - 1)))
    idx = offset[:, None].expand(-1, keys.size(1), -1)
    priority = torch.cat((trace.win_sal, trace.scores), -1) if m else keys.new_empty(0)

    def pack(x, old):
        current = _gather_heads(x, idx.clamp(0, x.size(2) - 1))
        bank = torch.where((idx < 0)[..., None], 0 if old is None else old[:, :, :s + w], current)
        bank[:, :, :s].masked_fill_((sink >= end)[:, None, :, None], 0)
        if not m:
            return bank
        salient = gather_history(x, trace.final, old, start, m, w, s)
        return torch.cat((bank, salient), 2)

    return (cursor, pack(keys, None if previous is None else previous[1]),
            pack(values, None if previous is None else previous[2]), priority)


def step(layer, q, k, v, state, evicted=None, *, partial=False):
    """Advance independent ring cursors, preserving [G,1,D] evictions for batch one."""
    cursor, keys, values, priority = state
    s, w, m = layer.attention_sink_size, layer.sliding_window_size, layer.heavy_hitter_slots
    slot = (cursor % w)[:, None, None].expand(-1, layer.num_kv_heads, 1)
    ring = (slot + s).unsqueeze(-1).expand_as(k.transpose(1, 2))
    if m:
        minimum, index = priority[..., w:].min(-1, keepdim=True)
        incoming = priority.gather(2, slot)
        keep = incoming > minimum
        if partial:
            keep = keep & (cursor[:, None, None] >= s + w)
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
    if partial and s:
        sink = (cursor[:, None] == torch.arange(s, device=q.device))[:, None, :, None]
        for bank, x in ((keys, k), (values, v)):
            old = bank[:, :, :s]
            old.copy_(torch.where(sink, x.transpose(1, 2), old))
    query = q[:, 0].unflatten(1, (layer.num_kv_heads, layer.kv_groups))
    scores = (query.float() @ keys.float().mT) * layer.attn_scaling
    if partial:
        pos = cursor[:, None]
        recent = pos - (pos - torch.arange(w, device=q.device)) % w
        live = torch.cat((torch.arange(s, device=q.device) <= pos, recent >= s), -1)
        scores[..., :s + w].masked_fill_(~live[:, None, None], -torch.inf)
        scores[..., s + w:].masked_fill_(priority[..., None, w:] < 0, -torch.inf)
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
