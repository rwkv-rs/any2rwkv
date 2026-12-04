"""Convert Qwen3.5 text checkpoints to Qwen3.5 with RWKV-7 TimeMix."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

from any2rwkv.cmix import IdentityCmixSurgeon
from any2rwkv.tmix import GDN2RWKVSurgeon, GQA2RWKVSurgeon
from any2rwkv.utils.cache import LastLayerCache
from any2rwkv.utils.datasets import build_packed_sequences
from any2rwkv.utils.metrics import ErrorReport

from .modeling import Qwen35RWKVConfig, Qwen35RWKVForCausalLM
from .presets import detect_variant


def load_source(checkpoint, **kwargs):
    config = AutoConfig.from_pretrained(checkpoint).get_text_config()
    model_class = (
        Qwen3_5MoeForCausalLM if detect_variant(config).kind == "moe" else Qwen3_5ForCausalLM
    )
    model = model_class.from_pretrained(checkpoint, config=config, **kwargs)
    if kwargs.get("output_loading_info"):
        loaded, info = model
        return loaded.eval(), info
    return model.eval()


def _homotopy_steps(surgeon, steps):
    if isinstance(surgeon, GDN2RWKVSurgeon):
        names = (
            ("lambda_a", "lambda_w"),
            ("lambda_norm", "lambda_g"),
            ("lambda_rho", "lambda_gamma"),
            ("lambda_front",),
        )
    else:
        names = (("lambda_denominator",), ("lambda_rope", "lambda_qk_norm"), ("lambda_feature",))
    active = {name: 0.0 for group in names for name in group}
    stages = []
    for group in names:
        for value in (0.5, 1.0):
            active.update(dict.fromkeys(group, value))
            stages.append({"steps": steps, **active})
    return stages


def _progress(report):
    return {
        **asdict(report),
        "completion_ratio": report.completion_ratio,
        "is_complete": report.is_complete,
    }


@torch.no_grad()
def convert_qwen35(
    source,
    *,
    calibration_ids=None,
    output_dir=None,
    mode="init_only",
    device=None,
    offload_source_layers=False,
    allow_incomplete=False,
    decay_scale=8.0,
    wkv_mode="fp32io16",
    intra_steps=1,
    block_steps=1,
    cache=None,
    polish=None,
):
    """Convert a loaded teacher and return (model, report), or (None, report) in audit mode."""
    if mode not in ("audit", "init_only", "full"):
        raise ValueError(f"unknown conversion mode {mode!r}")
    if mode == "full" and calibration_ids is None:
        raise ValueError("full conversion requires calibration token IDs")
    device = torch.device(device or source.device)
    source.to("cpu" if offload_source_layers else device).eval()
    variant = detect_variant(source.config)
    config = Qwen35RWKVConfig(source.config)
    config.rwkv_config.update(decay_scale=decay_scale, wkv_mode=wkv_mode)
    rwkv_config = config.get_rwkv_config()
    target = None
    if mode != "audit":
        # The original Cmix, norms, embedding and head are installed directly.
        with torch.device("meta"):
            target = Qwen35RWKVForCausalLM(config)
        target.model.embed_tokens = source.model.embed_tokens
        target.model.norm = source.model.norm
        target.lm_head = source.lm_head

    rotary = source.model.rotary_emb.to(device)
    if calibration_ids is None:
        calibration_ids = torch.randint(
            config.vocab_size, (2, 8), generator=torch.Generator().manual_seed(42)
        )
    base = source.model.embed_tokens(calibration_ids.to(source.model.embed_tokens.weight.device))
    teacher_hidden = base.to(device)
    student_hidden, first = teacher_hidden, None
    if cache is not None and mode == "full":
        cache.store(student_hidden, generation="current")
    position_ids = torch.arange(teacher_hidden.shape[1], device=device)[None]
    position_embeddings = rotary(teacher_hidden, position_ids)
    causal = torch.full(
        (teacher_hidden.shape[1], teacher_hidden.shape[1]),
        torch.finfo(teacher_hidden.dtype).min,
        device=device,
        dtype=teacher_hidden.dtype,
    ).triu(1)[None, None]
    output = Path(output_dir) if output_dir is not None else None
    report = {"variant": asdict(variant), "mode": mode, "layers": []}
    checks = []

    for index, source_layer in enumerate(source.model.layers):
        source_layer.to(device)
        gdn = source.config.layer_types[index] == "linear_attention"
        mixer = source_layer.linear_attn if gdn else source_layer.self_attn
        surgeon_type = GDN2RWKVSurgeon if gdn else GQA2RWKVSurgeon
        surgeon = surgeon_type(target_config=rwkv_config)
        normalized = source_layer.input_layernorm(teacher_hidden)
        next_teacher = source_layer(
            teacher_hidden, position_embeddings, None if gdn else causal, position_ids
        )
        entry = {"index": index, "source_tmix": source.config.layer_types[index]}
        if mode == "audit":
            audit = surgeon.step5_collect_metrics(mixer, None, normalized)
            entry["errors"] = [audit.to_dict()]
        else:
            layer = target.model.layers[index]
            layer.mlp, cmix = IdentityCmixSurgeon().run(
                source_layer.mlp, mode="init_only", strict=True
            )
            layer.input_layernorm = source_layer.input_layernorm
            layer.post_attention_layernorm = source_layer.post_attention_layernorm

            def fit_block(candidate, cached_hidden, cached_first):
                h = student_hidden if cached_hidden is None else cached_hidden.to(teacher_hidden)
                f = first if cached_first is None else cached_first.to(teacher_hidden)
                layer.tmix = candidate
                return [(None, next_teacher)], lambda _: layer(h, f)[0]

            layer.tmix, result = surgeon.run(
                mixer,
                normalized,
                mode=mode,
                warn=False,
                stages=_homotopy_steps(surgeon, intra_steps),
                cache=cache,
                block_forward=fit_block,
                block_steps=block_steps,
                target_block=layer,
            )
            student_hidden, first = layer(student_hidden, first)
            result.reports.append(
                ErrorReport.from_tensors("block", student_hidden, next_teacher, prefix="block_")
            )
            if cache is not None:
                cache.store(student_hidden, v_first=first)
                cache.advance()
            checks.append((index, result.progress["final"]))
            entry["progress"] = {
                stage: _progress(value) for stage, value in result.progress.items()
            }
            entry["cmix"] = _progress(cmix.progress["final"])
            entry["errors"] = [value.to_dict() for value in result.reports]
            if offload_source_layers:
                layer.cpu()
        report["layers"].append(entry)
        teacher_hidden = next_teacher
        if offload_source_layers:
            source_layer.cpu()
    if offload_source_layers:
        rotary.cpu()
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        (output / "surgery_report.json").write_text(json.dumps(report, indent=2) + "\n")
    for index, check in checks:
        if allow_incomplete:
            check.warn_if_incomplete(f"layer {index}")
        else:
            check.assert_complete(f"layer {index}")
    if target is not None:
        target.eval()
        if mode == "full" and polish is not None:
            with torch.enable_grad():
                polish(source, target)
        if output is not None:
            target.save_pretrained(output)
    return target, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("audit", "init_only", "full"), default="init_only")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--offload-source-layers", action="store_true")
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--decay-scale", type=float, default=8.0)
    parser.add_argument("--wkv-mode", choices=("fp32io16", "fp16"), default="fp32io16")
    parser.add_argument(
        "--calibration-tokens", type=Path, help="Packed token IDs in a safetensors file"
    )
    parser.add_argument("--calibration-count", type=int, default=8)
    parser.add_argument("--context-length", type=int, default=64)
    parser.add_argument("--intra-steps", type=int, default=1)
    parser.add_argument("--block-steps", type=int, default=1)
    args = parser.parse_args()

    source = load_source(
        args.source, dtype=torch.bfloat16 if "cuda" in args.device else torch.float32
    )
    if not args.offload_source_layers:
        source.to(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.source)
    ids = None
    if args.calibration_tokens:
        from safetensors.torch import load_file

        ids = load_file(args.calibration_tokens)["input_ids"]
    elif args.mode == "full":
        ids = build_packed_sequences(
            tokenizer, count=args.calibration_count, context_length=args.context_length
        ).input_ids
    cache = (
        LastLayerCache(args.output / "calibration_cache", 0)
        if (args.mode == "full" and args.offload_source_layers)
        else None
    )
    target, _ = convert_qwen35(
        source,
        calibration_ids=ids,
        output_dir=args.output,
        mode=args.mode,
        device=args.device,
        offload_source_layers=args.offload_source_layers,
        allow_incomplete=args.allow_incomplete,
        decay_scale=args.decay_scale,
        wkv_mode=args.wkv_mode,
        intra_steps=args.intra_steps,
        block_steps=args.block_steps,
        cache=cache,
    )
    if target is not None:
        tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    main()
