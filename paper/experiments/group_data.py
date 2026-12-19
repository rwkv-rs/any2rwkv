"""Extract eviction streams and dense targets without a historical student checkpoint."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

from any2rwkv.tmix.base import HybridSwaRwkvAttention, _gather_heads, _HeavyHitterEvictor

from .check_read import load_teacher
from .interventions import dense_far


def projections(layer, hidden, rotary):
    size = layer.head_dim
    shape = (*hidden.shape[:2], -1, size)
    q, gate = layer.q_proj(hidden).view(*shape[:-1], size * 2).chunk(2, dim=-1)
    k = layer.k_norm(layer.k_proj(hidden).view(shape))
    q, k = apply_rotary_pos_emb(layer.q_norm(q), k, *rotary, unsqueeze_dim=2)
    return q, k, layer.v_proj(hidden).view(shape), gate.sigmoid()


def retain(q, k, v, slots=384, window=1024, sinks=4):
    groups = q.shape[2] // k.shape[2]
    layer = SimpleNamespace(
        num_kv_heads=k.shape[2], kv_groups=groups, sliding_window_size=window,
        attention_sink_size=sinks,
        head_size=q.size(-1),
        heavy_hitter_slots=slots, attn_scaling=q.size(-1)**-0.5,
        heavy_hitter_evictor=_HeavyHitterEvictor(),
    )
    n = q.size(1)
    pos = torch.arange(n, device=q.device)[None]
    ring = torch.arange(-window, n, device=q.device)[None]
    padded = [F.pad(x.transpose(1, 2), (0, 0, slots + window, 0)) for x in (k, v)]
    local, logz, trace = HybridSwaRwkvAttention._salience_attention(
        layer, q, *padded, pos, None, None, None, ring,
    )
    start = slots + window + sinks
    return local, logz, trace, layer, start


def evictions(k, v, trace, start):
    idx = trace.writes[:, :, start:] - trace.final.shape[-1] - trace.win_sal.shape[-1]
    return tuple(_gather_heads(x.transpose(1, 2), idx)[0].contiguous() for x in (k, v))


def training_case(layer, hidden, rotary, chunk):
    q, k, v, gate = projections(layer, hidden, rotary)
    local, logz, trace, geometry, start = retain(q, k, v)
    key, value = evictions(k, v, trace, start)
    idx = torch.arange(start + chunk - 1, q.shape[1], chunk, device=q.device)
    info = SimpleNamespace(log_z=logz, trace=trace)
    mass, far = dense_far(geometry, (None, None, None, q, k, v, info), idx)
    return dict(key=key, value=value, query=q[0, idx], gate=gate[0, idx], logz=logz[0, idx],
                local=local[0, idx], mass=mass[0], far=far[0])


@torch.no_grad()
def extract(args):
    teacher = load_teacher(args.teacher, torch.device("cpu"))
    output = args.out
    output.mkdir(parents=True, exist_ok=True)
    for path in args.documents:
        inputs = load_file(path)
        for name, hidden in inputs.items():
            layer = teacher.model.layers[int(name)].self_attn
            pos = torch.arange(hidden.size(1))[None]
            rotary = teacher.model.rotary_emb(hidden, pos)
            data = training_case(layer, hidden, rotary, args.chunk)
            dest = output / f"{path.stem}-{name}.safetensors"
            assert not dest.exists()
            save_file({k: v.contiguous() for k, v in data.items()}, dest)
        print(json.dumps(dict(document=path.stem, layers=len(inputs))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("documents", type=Path, nargs="+")
    parser.add_argument("--chunk", type=int, default=64)
    extract(parser.parse_args())
