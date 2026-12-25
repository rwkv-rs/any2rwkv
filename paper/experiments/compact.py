"""Batch-one compact cache for the two exact policies, starting from a full prefill."""

from contextlib import ExitStack, contextmanager
from copy import copy
from functools import partial
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

from any2rwkv.tmix.base import _gather_heads
from any2rwkv.tmix.micro_dplr import BinaryDPLRJournal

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

    return torch.tensor([length], device=keys.device), pack(keys), pack(values), priority


def step(layer, q, k, v, state, evicted=None):
    cursor, keys, values, priority = state
    s, w, m = layer.attention_sink_size, layer.sliding_window_size, layer.heavy_hitter_slots
    slot = cursor % w
    if m:
        minimum, index = priority[..., w:].min(-1, keepdim=True)
        incoming = priority.index_select(-1, slot)
        keep = incoming > minimum
        priority.scatter_(2, index + w, torch.where(keep, incoming, minimum))
        target = (index + w + s).unsqueeze(-1).expand(-1, -1, -1, layer.head_size)
        for bank in (keys, values):
            old = bank.gather(2, target)
            new = bank.index_select(2, slot + s)
            if evicted is not None:
                evicted.append(torch.where(keep.unsqueeze(-1), old, new)[0])
            bank.scatter_(2, target, torch.where(keep.unsqueeze(-1), new, old))
    keys.index_copy_(2, slot + s, k.transpose(1, 2))
    values.index_copy_(2, slot + s, v.transpose(1, 2))
    query = q[:, 0].unflatten(1, (layer.num_kv_heads, layer.kv_groups))
    scores = (query.float() @ keys.float().mT) * layer.attn_scaling
    if m:
        delta = scores[..., :s + w].softmax(-1)[..., s:].sum(2)
        priority[..., :w].add_(delta).index_fill_(2, slot, 0)
    cursor.add_(1)
    return (scores.softmax(-1) @ values.float()).flatten(1, 2).unsqueeze(1), scores


class CompactDraftTree:
    """Read-only, binary MTP expansion from a full batch-one compact cache.

    Pass the state dict used by longbench.blockwise_decode_step. Each advance
    consumes projected Q/K/V in sibling order; the caller selects the tokens.
    This experiment uses the default raw-count, learned readout. It never
    commits a branch. Advance the accepted tokens normally before reset().
    """

    def __init__(self, net, st, levels=2):
        self.journal = BinaryDPLRJournal(net, st["state"], levels)
        self.reset(st)

    def reset(self, st):
        layer = st["geom"]
        s, w, m = layer.attention_sink_size, layer.sliding_window_size, layer.heavy_hitter_slots
        cursor, keys, values, priority = st["cache"]
        capacity = s + w + m
        if m <= 0 or w < self.journal.levels:
            raise ValueError("the write levels must fit in the window with ranked slots")
        if (keys.shape != (1, 2, capacity, 256) or values.shape != keys.shape
                or priority.shape != (1, 2, w + m) or cursor.shape != (1,)
                or st["count"].numel() != 1):
            raise ValueError("expected a single compact bank with a raw count")
        tensors = (cursor, values, priority, st["state"], st["count"])
        if any(x.device != keys.device for x in tensors):
            raise ValueError("compact and recurrent caches must share one device")
        if cursor.item() < capacity:
            raise ValueError("prefill the entire compact bank before expansion")
        self.journal.reset(st["state"])
        self.sinks, self.window, self.scale = s, w, layer.attn_scaling
        self.cursor, self.count = cursor, st["count"].reshape(1)
        self.root = (keys[0], values[0])
        self.priority = priority
        self.order = torch.arange(capacity, device=keys.device)[None, None].expand(1, 2, -1)
        self.history = None

    @torch.no_grad()
    def advance(self, q, k, v):
        """Return blended [children, 8, 256] outputs before the outer gate."""
        n = len(self.order)
        if self.journal.level >= self.journal.levels:
            raise ValueError("draft journal capacity exceeded")
        children_count = 2 * n
        if (q.shape != (children_count, 8, 256) or k.shape != (children_count, 2, 256)
                or v.shape != k.shape):
            raise ValueError(f"expected {children_count} children in sibling order")
        if any(x.device != self.cursor.device for x in (q, k, v)):
            raise ValueError("draft inputs must be on the cache device")
        s, w = self.sinks, self.window
        slot = (self.cursor + self.journal.level) % w
        minimum, index = self.priority[..., w:].min(-1, keepdim=True)
        incoming = self.priority.index_select(-1, slot)
        dest = torch.where(incoming > minimum, index + w + s, slot + s)
        # No second wrap: every eviction still points into the immutable root.
        old = self.order.gather(-1, dest).squeeze(-1)
        group = torch.arange(2, device=q.device)[:, None]
        key, value = (x[group, old.T] for x in self.root)
        reads = self.journal.advance(key, value, q)

        # Copy only scalar scores and indices per child. K/V stay at the root
        # or in the short suffix carried by the current frontier.
        priority = self.priority.scatter(2, index + w, torch.maximum(incoming, minimum))
        order = self.order.scatter(2, dest, (slot + s).expand_as(dest))
        order.index_fill_(2, slot + s, order.size(2) + self.journal.level - 1)
        self.order = order.repeat_interleave(2, dim=0)
        # [K/V, child, group, suffix, channel], matching query's batch axes.
        new = torch.stack((k, v)).float().unsqueeze(-2)
        if self.history is not None:
            new = torch.cat((self.history.repeat_interleave(2, dim=1), new), dim=-2)
        self.history = new

        def grouped(x):
            return x.transpose(0, 1).reshape(2, children_count * 4, -1)

        def children(x):
            return x.view(2, children_count, 4, -1).transpose(0, 1)

        query = q.float().reshape(children_count, 2, 4, 256)
        scores = children(grouped(query) @ self.root[0].float().mT)
        suffix = query @ new[0].mT
        packed = torch.cat((scores, suffix), dim=-1) * self.scale
        indices = self.order.unsqueeze(2).expand(-1, -1, 4, -1)
        logits = packed.gather(-1, indices)
        mass = torch.zeros_like(packed).scatter_(-1, indices, logits.softmax(-1))
        capacity = self.order.size(2)
        local = children(grouped(mass[..., :capacity]) @ self.root[1].float())
        local = local + mass[..., capacity:] @ new[1]
        delta = logits[..., :s + w].softmax(-1)[..., s:].sum(2)
        self.priority = priority.repeat_interleave(2, dim=0)
        self.priority[..., :w].add_(delta).index_fill_(2, slot, 0)
        count = (self.count + self.journal.level).expand(children_count)
        return self.journal.net.blend_reads(
            q, logits.logsumexp(-1).flatten(1), count, reads,
            local.reshape(children_count, 8, 4, 64),
        )


class CompactDraftGraphs:
    """Capture independent binary prefixes on one CUDA stream and reuse their scratch.

    build(tree, depth) returns int64 sibling-ordered paths [2**depth, depth].
    It selects the first pair from root logits, then calls tree.advance once per
    additional token. Its inputs and the committed bank must stay at fixed addresses.
    Update them in place on the construction stream before replay.
    """

    @torch.no_grad()
    def __init__(self, net, st, build, *, levels=2):
        if not st["state"].is_cuda:
            raise ValueError("draft graphs require a CUDA state")
        self.depth = levels + 1
        self._tree = CompactDraftTree(net, st, levels)
        self._build = build
        self._paths = st["state"].new_empty((1 << self.depth, self.depth), dtype=torch.long)
        self._graphs = {}
        device = self._paths.device
        self._owner = torch.cuda.current_stream(device)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(self._owner)
        with torch.cuda.device(device), torch.cuda.stream(stream):
            pool = torch.cuda.graph_pool_handle()
            for depth in range(self.depth, 0, -1):
                self._expand(depth)  # Warm up every shape before capture.
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool, stream=stream):
                    self._expand(depth)
                self._graphs[depth] = graph
        self._owner.wait_stream(stream)

    def _expand(self, depth):
        # Reset Python cursors without allocating a new journal or capturing
        # reset's host-side prefill check. The pristine tree owns the root indices.
        tree = copy(self._tree)
        tree.journal = copy(tree.journal)
        tree.journal.levels = depth - 1
        paths = self._build(tree, depth)
        if tree.journal.level != depth - 1:
            raise ValueError("expected one tree advance per token after the root choice")
        if (paths.shape != (1 << depth, depth) or paths.dtype != torch.long
                or paths.device != self._paths.device):
            raise ValueError("expected binary int64 paths on the draft device")
        # Duplicate prefixes into their full-tree leaf slots. The verifier may
        # only consume the first depth columns, even when zero is a valid token.
        rows = self._paths.view(1 << depth, -1, self.depth)
        rows[..., :depth].copy_(paths[:, None, :])
        rows[..., depth:].zero_()

    def replay(self, remaining: int, out: torch.Tensor) -> int:
        """Copy the padded tree to caller-owned storage and return its usable width."""
        if type(remaining) is not int or remaining < 0:
            raise ValueError("expected a nonnegative remaining token budget")
        if (out.shape != self._paths.shape or out.dtype != torch.long
                or out.device != self._paths.device):
            raise ValueError("expected an int64 output matching the full tree on the draft device")
        if torch.cuda.current_stream(out.device) != self._owner:
            raise RuntimeError("replay must run on the construction stream")
        depth = min(self.depth, remaining)
        if depth:
            self._graphs[depth].replay()
            out.copy_(self._paths)
        else:
            out.zero_()
        return depth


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
