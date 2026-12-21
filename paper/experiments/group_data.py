"""Extract eviction streams and dense targets without a historical student checkpoint."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
from transformers.models.lfm3.modeling_lfm3 import apply_rotary_pos_emb as apply_lfm3_rotary
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

from any2rwkv.tmix.base import HybridSwaRwkvAttention, _gather_heads, _HeavyHitterEvictor
from examples.qwen3_5.convert import load_source

from .check_read import load_teacher
from .interventions import dense_far


def global_attention_layers(model) -> list[int]:
    cfg = model.config.get_text_config()
    return [i for i, kind in enumerate(cfg.layer_types) if kind == "full_attention"]


def ensure_lfm3_proportional_rope(model, *, fix=False) -> dict:
    """Check the global frequencies without replacing the sliding layer's RoPE buffers."""
    cfg = model.config.get_text_config()
    if cfg.model_type != "lfm3":
        return {}
    rotary = model.model.rotary_emb
    kind = "full_attention"
    params = cfg.rope_parameters[kind]
    freq = rotary.full_attention_inv_freq
    half = cfg.head_dim // 4
    valid = (
        params["rope_type"] == rotary.rope_type[kind] == "proportional"
        and freq.shape == (2 * half,)
        and (freq[:half] > 0).all() and (freq[half:] == 0).all()
    )
    if not valid:
        if not fix:
            raise ValueError("LFM3 full_attention requires proportional half-dimensional RoPE")
        params.update(rope_type="proportional", partial_rotary_factor=0.5)
        inv, scale = ROPE_INIT_FUNCTIONS["proportional"](cfg, freq.device, layer_type=kind)
        rotary.rope_type[kind] = "proportional"
        rotary.full_attention_inv_freq = inv
        rotary.full_attention_original_inv_freq = inv.clone()
        rotary.full_attention_attention_scaling = scale
        return ensure_lfm3_proportional_rope(model)
    return dict(rope_type=params["rope_type"], nonzero=half, zero=half)


def load_p0_teacher(model_dir, device, *, dtype=torch.bfloat16):
    device = torch.device(device)
    cfg = AutoConfig.from_pretrained(model_dir).get_text_config()
    if cfg.model_type == "lfm3":
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, config=cfg, dtype=dtype, device_map={"": str(device)},
        )
        ensure_lfm3_proportional_rope(model, fix=True)
    elif dtype == torch.bfloat16:
        model = load_teacher(model_dir, device)
    else:
        model = load_source(model_dir, dtype=dtype, device=device, preserve_gdn_precision=True)
    return model.eval().requires_grad_(False)


def rotary_embeddings(model, hidden, pos, layer_type="full_attention"):
    rotary = model.model.rotary_emb
    if model.config.get_text_config().model_type == "lfm3":
        return rotary(hidden, pos, layer_type=layer_type)
    return rotary(hidden, pos)


def projections(layer, hidden, rotary):
    size = layer.head_dim
    shape = (*hidden.shape[:2], -1, size)
    query = layer.q_proj(hidden)
    if hasattr(layer, "g_proj"):
        q = query.view(shape)
        gate = (layer.g_proj(hidden).sigmoid().unsqueeze(-1) if layer.g_proj is not None
                else torch.ones_like(q[..., :1]))
        rotate = apply_lfm3_rotary
    else:
        q, gate = query.view(*shape[:-1], size * 2).chunk(2, dim=-1)
        gate = gate.sigmoid()
        rotate = apply_rotary_pos_emb
    q = layer.q_norm(q)
    k = layer.k_norm(layer.k_proj(hidden).view(shape))
    q, k = rotate(q, k, *rotary, unsqueeze_dim=2)
    return q, k, layer.v_proj(hidden).view(shape), gate


def p0_byte_budget(cfg, *, blocks=None, rank=64, state_dtype=torch.float16,
                   kv_dtype=torch.bfloat16) -> dict:
    groups, width = cfg.num_key_value_heads, cfg.head_dim
    if blocks is None:
        blocks = width // rank
    if blocks <= 0 or width % blocks:
        raise ValueError("blocks must divide head_dim")
    state_bytes = groups * blocks * rank * (width // blocks) * state_dtype.itemsize
    slot_bytes = groups * (2 * width * kv_dtype.itemsize + 4)
    extra_slots, spare_bytes = divmod(state_bytes, slot_bytes)
    if state_bytes == 65536 and rank == 64 and kv_dtype.itemsize == 2:
        assert extra_slots == 31
    return dict(blocks=blocks, state_bytes=state_bytes, slot_bytes=slot_bytes,
                extra_slots=extra_slots, spare_bytes=spare_bytes)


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
    teacher = load_p0_teacher(args.teacher, torch.device("cpu"))
    output = args.out
    output.mkdir(parents=True, exist_ok=True)
    for path in args.documents:
        inputs = load_file(path)
        for name, hidden in inputs.items():
            layer = teacher.model.layers[int(name)].self_attn
            pos = torch.arange(hidden.size(1))[None]
            rotary = rotary_embeddings(teacher, hidden, pos)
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
