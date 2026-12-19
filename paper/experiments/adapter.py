"""Reconstruct the dense dual-bank conversions from the native model and fitted tensors."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from examples.qwen3_5.convert import _safetensor_shards

from .check_read import load_teacher


def digest(x):
    return hashlib.sha256(x.contiguous().view(torch.uint8).numpy()).hexdigest()


def inherited(teacher):
    """Map original weights to the saved names, including the interleaved output gate."""
    result = {"model.embed_tokens.weight": teacher.model.embed_tokens.weight,
              "model.norm.weight": teacher.model.norm.weight}
    if not teacher.config.tie_word_embeddings:
        result["lm_head.weight"] = teacher.lm_head.weight
    for i, layer in enumerate(teacher.model.layers):
        prefix = f"model.layers.{i}."
        for name, param in layer.named_parameters():
            if not name.startswith("self_attn."):
                result[prefix + name.replace("linear_attn.", "tmix.")] = param
        if not hasattr(layer, "self_attn"):
            continue
        attn = layer.self_attn
        dst = prefix + "tmix."
        for name in ("k_proj", "v_proj", "o_proj", "k_norm", "q_norm"):
            result[dst + name + ".weight"] = getattr(attn, name).weight
        d = attn.head_dim
        q, gate = attn.q_proj.weight.unflatten(0, (-1, 2 * d)).chunk(2, dim=1)
        result[dst + "r_proj.weight"] = q.flatten(0, 1)
        result[dst + "g1"] = gate.flatten(0, 1).T
        result[dst + "g2"] = torch.eye(q.size(0) * d, dtype=q.dtype)
    return result


def clean(config):
    if isinstance(config, dict):
        return {k: clean(v) for k, v in config.items() if k != "_name_or_path"}
    if isinstance(config, list):
        return [clean(v) for v in config]
    return config


@torch.no_grad()
def export(teacher, source, out):
    original = inherited(teacher)
    extra, hashes = {}, {}
    for path in _safetensor_shards(source):
        for name, tensor in load_file(path).items():
            if name in original:
                assert torch.equal(tensor, original.pop(name).to(tensor)), name
            else:
                assert ".tmix." in name and int(name.split(".")[2]) % 4 == 3
                extra[name] = tensor
            hashes[name] = [str(tensor.dtype).split(".")[-1], digest(tensor)]
    assert not original
    out.mkdir(parents=True)
    config = clean(json.loads((source / "config.json").read_text()))
    (out / "config.json").write_text(json.dumps(config, indent=2))
    (out / "hashes.json").write_text(json.dumps(hashes, indent=2))
    save_file(extra, out / "adapter.safetensors")
    print(f"Stored {len(extra)} conversion tensors, verified {len(hashes)} total")


@torch.no_grad()
def reconstruct(teacher, source):
    params = inherited(teacher)
    extra = load_file(source / "adapter.safetensors")
    assert not (params.keys() & extra.keys())
    params.update(extra)
    hashes = json.loads((source / "hashes.json").read_text())
    assert params.keys() == hashes.keys()
    for name, (dtype, expected) in hashes.items():
        tensor = params[name].to(getattr(torch, dtype)).contiguous()
        assert digest(tensor) == expected, name
        params[name] = tensor
    return params


def current_names(config, params):
    """Translate the original dual-bank snapshot after checking its original hashes."""
    renamed = {
        "gqa_local_window": "sliding_window_size",
        "gqa_sink_tokens": "attention_sink_size",
        "gqa_far_eviction_only": "recurrent_on_eviction",
        "gqa_far_positive_bank": "dual_recurrent_state",
        "gqa_far_salience_slots": "heavy_hitter_slots",
    }
    config = {renamed.get(k, k.replace("gqa_far_", "recurrent_")): v for k, v in config.items()}
    params = {k.replace(".far_pos_", ".kernel_state_").replace(".far_", ".recurrent_"): v
              for k, v in params.items()}
    return config, params


def restore(teacher, source, out):
    config, params = current_names(
        json.loads((source / "config.json").read_text()), reconstruct(teacher, source)
    )
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    save_file(params, out / "model.safetensors", metadata={"format": "pt"})
    print(f"Verified {len(params)} reconstructed tensors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["restore", "export"])
    for name in ("teacher", "source", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    operation = restore if args.operation == "restore" else export
    operation(load_teacher(args.teacher, torch.device("cpu")), args.source, args.out)
