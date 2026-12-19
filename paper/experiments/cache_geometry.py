"""Independently check the KV denominator and the two matrix banks on CPU."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from examples.qwen3_5.modeling import Qwen35RWKVCache, Qwen35RWKVConfig


def geometry(teacher, student):
    config = Qwen35RWKVConfig.from_pretrained(student)
    original = json.loads((teacher / "config.json").read_text())["text_config"]
    indices = [i for i, kind in enumerate(original["layer_types"]) if kind == "full_attention"]
    path = teacher / "model.safetensors.index.json"
    shards = json.loads(path.read_text())["weight_map"] if path.exists() else {}
    cache = Qwen35RWKVCache(config)
    hidden = torch.zeros(1, 1, config.hidden_size, dtype=torch.bfloat16)
    rows = []
    for i in indices:
        widths = []
        for name in ("k", "v"):
            key = f"model.language_model.layers.{i}.self_attn.{name}_proj.weight"
            with safe_open(teacher / shards.get(key, "model.safetensors"), framework="pt") as f:
                tensor = f.get_slice(key)
                assert tensor.get_dtype() == "BF16"
                widths.append(tensor.get_shape()[0])
        shift, state, channel = cache.layer_states(i, hidden, training=False)
        heads, dim = original["num_attention_heads"], original["head_dim"]
        assert widths == [original["num_key_value_heads"] * dim] * 2
        assert tuple(state.shape) == (1, 2 * heads, dim, dim)
        assert len({x.data_ptr() for x in (shift, state, channel)}) == 3
        kv = sum(widths) * hidden.element_size()
        matrix_bytes = state.untyped_storage().nbytes()
        assert matrix_bytes == state.nbytes
        rows.append(dict(
            query_heads=heads, kv_heads=original["num_key_value_heads"],
            k_v_widths=widths, kv_bytes=kv, matrix_shape=list(state.shape),
            matrix_dtype=str(state.dtype), matrix_bytes=matrix_bytes,
            shift_bytes=shift.nbytes + channel.nbytes,
            one_bank_positions=matrix_bytes / (2 * kv), both_banks_positions=matrix_bytes / kv,
        ))
    assert all(row == rows[0] for row in rows)
    return dict(layers=indices, **rows[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("student", type=Path)
    args = parser.parse_args()
    print(json.dumps(geometry(args.teacher, args.student), indent=2))
