"""Convert Qwen3.5 text checkpoints to Qwen3.5 with RWKV-7 TimeMix."""

import argparse
import hashlib
import json
import math
import os
from collections import defaultdict
from contextlib import ExitStack
from copy import copy, deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from re import escape
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import torch.distributed as dist
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoTokenizer, GenerationConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM
from transformers.models.rwkv.modeling_rwkv import RwkvAttention
from transformers.utils import logging as transformers_logging

from any2rwkv.cmix import IdentityCmixSurgeon
from any2rwkv.tmix import GDN2RWKVSurgeon, GQA2RWKVSurgeon, evaluate_gqa_recall
from any2rwkv.tmix.base import GaugeRwkvAttention, HybridSwaRwkvAttention, rebalance_rwkv_gauge
from any2rwkv.tmix.gqa2rwkv import (
    SampledFarTargets,
    _parts,
    _project_output,
    calibrate_kernel_state,
    positive_mass_loss,
    require_gqa_acceptance,
)
from any2rwkv.utils.cache import LastLayerCache
from any2rwkv.utils.datasets import build_packed_sequences
from any2rwkv.utils.metrics import ErrorReport
from any2rwkv.utils.protocols import (
    DistillConfig,
    SurgeryState,
    distill_lr_schedule,
    distill_parameter_groups,
)

from .modeling import (
    _GDN_FP32_PARAMETERS,
    Qwen35RWKVConfig,
    Qwen35RWKVForCausalLM,
    _configure_moe_experts_impl,
    _mixed_precision_dtype,
    apply_mixed_precision,
)
from .presets import detect_variant

DEFAULT_GLOBAL_KL_LR = 3e-5
DEFAULT_GLOBAL_KL_HIDDEN_WEIGHT = 1.0


def load_source(checkpoint, *, device=None, preserve_gdn_precision=False, **kwargs):
    config = AutoConfig.from_pretrained(checkpoint).get_text_config()
    model_class = (
        Qwen3_5MoeForCausalLM if detect_variant(config).kind == "moe" else Qwen3_5ForCausalLM
    )
    if device is not None and torch.device(device).type == "cuda":
        kwargs.setdefault("device_map", {"": str(device)})
        kwargs.setdefault("low_cpu_mem_usage", True)
    if preserve_gdn_precision:
        class SourceWithFP32GDN(model_class):
            _keep_in_fp32_modules_strict = [
                rf"\.linear_attn\.{escape(name)}$" for name in _GDN_FP32_PARAMETERS
            ]

            @classmethod
            def is_custom_code(cls):
                # This subclass only changes loading dtypes. Keep Qwen's checkpoint mappings.
                return False

        model_class = SourceWithFP32GDN
    output_loading_info = kwargs.pop("output_loading_info", False)
    model, info = model_class.from_pretrained(
        checkpoint, config=config, output_loading_info=True, **kwargs,
    )
    _configure_moe_experts_impl(model)
    if output_loading_info:
        return model.eval(), info
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError(f"Incomplete Qwen source checkpoint at {checkpoint}: {info}")
    return model.eval()


def _safetensor_shards(path):
    single = path / "model.safetensors"
    if single.is_file():
        with safe_open(single, framework="pt") as weights:
            return {single: weights.keys()}
    weight_map = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    shards = defaultdict(list)
    for name, shard in weight_map.items():
        shards[path / shard].append(name)
    return shards


def _matches_checkpoint(weight, reference, dtype):
    if weight.shape != reference.shape:
        return False
    # Expert tensors can be several GiB. Compare with bounded transfer and cast workspace.
    chunk_size = (64 << 20) // max(weight.element_size(), reference.element_size())
    return all(
        torch.equal(saved.to(device=live.device, dtype=dtype), live.to(dtype))
        for saved, live in zip(
            weight.flatten().split(chunk_size), reference.flatten().split(chunk_size), strict=True,
        )
    )


@torch.no_grad()
def _load_global_kl_target(
    checkpoint, source, device, dtype, *, restore_gdn=False, recurrent_readout_rank=0,
    dual_recurrent_state=False, heavy_hitter_slots=0,
):
    """Load a student while reusing matching weights from its resident teacher."""
    config = Qwen35RWKVConfig.from_pretrained(checkpoint)
    if heavy_hitter_slots:
        config.heavy_hitter_slots = heavy_hitter_slots
    add_positive = dual_recurrent_state and not config.dual_recurrent_state
    if add_positive:
        config.dual_recurrent_state = True
    add_readout = recurrent_readout_rank > 0 and not config.recurrent_readout_rank
    if add_readout:
        if not config.gqa_frontend_kwargs():
            raise ValueError("Adding a recurrent readout requires a GQA frontend checkpoint")
        config.recurrent_readout_rank = recurrent_readout_rank
    elif recurrent_readout_rank and recurrent_readout_rank != config.recurrent_readout_rank:
        raise ValueError("Recurrent readout rank differs from the checkpoint")
    config.preserve_native_gdn_precision = (
        restore_gdn or getattr(config, "preserve_native_gdn_precision", False)
    )
    if dtype == torch.bfloat16:
        config.mixed_precision_dtype = "bfloat16"
    with torch.device("meta"):
        target = Qwen35RWKVForCausalLM(config)
    if (checkpoint / "generation_config.json").is_file():
        target.generation_config = GenerationConfig.from_pretrained(checkpoint)

    # Decoder norms have their own FP32 weights in the student.
    shared_modules = {
        "model.embed_tokens": source.model.embed_tokens,
        "lm_head": source.lm_head,
    }
    for index, layer in enumerate(source.model.layers):
        prefix = f"model.layers.{index}"
        shared_modules[f"{prefix}.mlp"] = layer.mlp
        if not config.is_rwkv_layer(index):
            shared_modules[f"{prefix}.tmix"] = layer.linear_attn
    shared_parameters = {
        f"{prefix}.{name}": param
        for prefix, module in shared_modules.items()
        for name, param in module.named_parameters()
    }
    missing = target.state_dict(keep_vars=True)
    for shard, names in _safetensor_shards(checkpoint).items():
        with safe_open(shard, framework="pt") as weights:
            for name in names:
                placeholder = missing.pop(name)
                weight = weights.get_tensor(name)
                if weight.shape != placeholder.shape:
                    raise ValueError(f"Shape mismatch for {name} in {checkpoint}")
                expected_dtype = _mixed_precision_dtype(
                    name, dtype, preserve_native_gdn_precision=config.preserve_native_gdn_precision,
                )
                reference = shared_parameters.get(name)
                restore_param = (
                    restore_gdn and reference is not None
                    and name.rpartition(".tmix.")[2] in _GDN_FP32_PARAMETERS
                )
                if restore_param and not _matches_checkpoint(weight, reference, weight.dtype):
                    raise ValueError(f"Retained GDN parameter {name} differs from source")
                if restore_param or (
                    reference is not None and reference.dtype == expected_dtype
                    and _matches_checkpoint(weight, reference, expected_dtype)
                ):
                    value = reference
                else:
                    value = weight.to(device=device, dtype=expected_dtype, copy=True)
                    if isinstance(placeholder, nn.Parameter):
                        value = nn.Parameter(value, requires_grad=placeholder.requires_grad)
                parent, _, key = name.rpartition(".")
                setattr(target.get_submodule(parent), key, value)

    missing_keys = set(missing)
    target.tie_weights(missing_keys=missing_keys, recompute_mapping=False)
    for index, layer in enumerate(target.model.layers):
        if config.is_rwkv_layer(index):
            mixer = layer.tmix
            name = f"model.layers.{index}.tmix.r_scale"
            if name in missing_keys:
                mixer.r_scale = torch.ones_like(mixer.r_scale, device=device)
                missing_keys.remove(name)
            if add_readout and isinstance(mixer, HybridSwaRwkvAttention):
                for key in ("recurrent_readout_a", "recurrent_readout_c", "recurrent_readout_b"):
                    weight = torch.empty_like(getattr(mixer, key), device=device)
                    setattr(mixer, key, nn.Parameter(weight))
                    missing_keys.remove(f"model.layers.{index}.tmix.{key}")
                mixer._initialize_far_readout()
            if add_positive and isinstance(mixer, HybridSwaRwkvAttention):
                for key, param in list(mixer.named_parameters()):
                    if key.startswith("kernel_state_"):
                        parent, _, leaf = key.rpartition(".")
                        weight = torch.empty_like(param, device=device, dtype=torch.float32)
                        setattr(mixer.get_submodule(parent), leaf, nn.Parameter(weight))
                        missing_keys.remove(f"model.layers.{index}.tmix.{key}")
                mixer._initialize_kernel_state()
            if isinstance(mixer, HybridSwaRwkvAttention) and mixer.rotary is not None:
                # RoPE buffers are non-persistent and were constructed on meta.
                with torch.device(device):
                    mixer.rotary = type(mixer.rotary)(mixer.rotary.config)
    if missing_keys:
        raise ValueError(f"Missing weights in {checkpoint}: {sorted(missing_keys)}")
    for prefix, module in shared_modules.items():
        current = target.get_submodule(prefix)
        if all(param is shared_parameters[f"{prefix}.{name}"]
               for name, param in current.named_parameters()):
            target.set_submodule(prefix, module)
    _configure_moe_experts_impl(target)
    return target.eval()


def _homotopy_steps(steps, *, epoch_training):
    if not steps:
        return []
    names = (("lambda_denominator",), ("lambda_rope", "lambda_qk_norm"), ("lambda_feature",))
    active = {name: 0.0 for group in names for name in group}
    stages = []
    for group in names:
        for value in (1.0,) if epoch_training and "lambda_feature" not in group else (0.5, 1.0):
            active.update(dict.fromkeys(group, value))
            stages.append({"steps": None if epoch_training else steps, **active})
    return stages


def _progress(report):
    return {
        **asdict(report),
        "completion_ratio": report.completion_ratio,
        "is_complete": report.is_complete,
    }


def _validation_count(count, fraction):
    return min(count - 1, max(1, int(count * fraction))) if count > 1 and fraction else 0


def _gqa_recall(mixer, *, verify_reference=False, bank_width=None):
    return evaluate_gqa_recall(
        mixer,
        use_flash=mixer.r_proj.weight.is_cuda and mixer.r_proj.weight.dtype == torch.bfloat16,
        verify_reference=verify_reference,
        bank_width=bank_width,
    )


def _downstream_norm_block_loss(next_norm):
    def loss(prediction, teacher):
        pred_norm = next_norm(prediction).float()
        target_norm = next_norm(teacher).float()
        diff = pred_norm - target_norm
        norm_nmse = diff.square().sum() / target_norm.square().sum().clamp_min(1e-12)
        ch_rms = target_norm.detach().square().mean(dim=(0, 1), keepdim=True).sqrt().clamp_min(1e-4)
        channel_balanced = (diff / ch_rms).square().mean()
        cosine_loss = (1.0 - F.cosine_similarity(pred_norm, target_norm, dim=-1, eps=1e-8)).mean()
        return (norm_nmse + channel_balanced + cosine_loss) / 3.0

    return loss


def _save_safetensors(path, tensors, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        staging = Path(temporary.name)
    try:
        save_file(
            {name: value.detach().cpu().contiguous() for name, value in tensors.items()},
            staging,
            metadata=metadata,
        )
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def _save_layer(path, mixer, entry, conversion_key):
    _save_safetensors(
        path, mixer.state_dict(), {"report": json.dumps(entry), "conversion_key": conversion_key}
    )


def _load_layer(path, mixer, conversion_key):
    with safe_open(path, framework="pt") as checkpoint:
        metadata = checkpoint.metadata()
        if metadata["conversion_key"] != conversion_key:
            raise ValueError(f"Layer checkpoint does not match this conversion: {path}")
        tensors = {name: checkpoint.get_tensor(name) for name in checkpoint.keys()}
        if isinstance(mixer, GaugeRwkvAttention):
            tensors.setdefault("r_scale", mixer.r_scale)
        mixer.load_state_dict(tensors)
    return json.loads(metadata["report"])


def _training_batches(packs, size, seed, *, rank, world_size):
    generator = torch.Generator().manual_seed(seed)
    count = sum(map(len, packs))
    global_batch = size * world_size
    order = torch.empty(0, dtype=torch.long)
    while True:
        while len(order) < global_batch:
            order = torch.cat((order, torch.randperm(count, generator=generator)))
        indices = order[rank * size : (rank + 1) * size]
        batch = torch.empty((size, packs[0].shape[1]), dtype=torch.long)
        start = 0
        for pack in packs:
            stop = start + len(pack)
            selected = (indices >= start) & (indices < stop)
            rows = indices[selected] - start
            # PyTorch advanced indexing does not support uint32 on CPU.
            if pack.dtype == torch.uint32:
                values = torch.from_numpy(pack.numpy()[rows.numpy()])
            else:
                values = pack[rows]
            batch[selected] = values.to(device=batch.device, dtype=batch.dtype)
            start = stop
        yield batch
        order = order[global_batch:]


def _decoder_states(model, ids, *, capture):
    if not capture:
        outputs = model(input_ids=ids, use_cache=False, output_hidden_states=False)
        return outputs.last_hidden_state, ()
    # Both models expose the normalized final state in hidden_states[-1].
    final_layer = []
    with model.norm.register_forward_pre_hook(lambda _, args: final_layer.append(args[0])):
        outputs = model(input_ids=ids, use_cache=False, output_hidden_states=True)
    return outputs.last_hidden_state, (*outputs.hidden_states[1:-1], final_layer[0])


def _far_query_positions(ids, start, count, generator=None):
    """Sample one query per stratum in each document, or a fixed grid for validation."""
    length = ids.size(1)
    count = min(count, length - start)
    if generator is None:
        grid = torch.linspace(start, length - 1, count, device=ids.device)
        return grid.round().long().expand(len(ids), -1)
    edges = start + torch.arange(count + 1, device=ids.device) * (length - start) // count
    jitter = torch.rand(len(ids), count, device=ids.device, generator=generator)
    return edges[:-1] + (jitter * edges.diff()).long()


@torch.no_grad()
def _sampled_far_targets(
    attn, rotary, hidden, queries, window, sink, *, positive=False, salient_mask=None,
):
    """Project full and local teacher attention on the same normalized student inputs."""
    hidden = hidden.to(attn.q_proj.weight)
    query, key, value, gate = _parts(attn, hidden, rotary)[-4:]
    rows = torch.arange(len(hidden), device=hidden.device)[:, None]
    query = query.transpose(1, 2)[rows, queries].transpose(1, 2)
    gate = gate[rows, queries]
    scores = (query @ key.mT) * attn.scaling
    positions = torch.arange(hidden.size(1), device=hidden.device)
    delta = queries[:, :, None] - positions
    causal = delta >= 0
    local = causal & ((delta < window) | (positions < sink))

    exact = local[:, None]
    if salient_mask is not None:
        groups = scores.size(1) // salient_mask.size(1)
        exact = exact | salient_mask.repeat_interleave(groups, 1)
    local_scores = scores.masked_fill(~exact, -torch.inf)
    local_heads = local_scores.softmax(-1) @ value
    local_out = _project_output(attn, local_heads, gate)
    if not positive:
        full = scores.masked_fill_(~causal[:, None], -torch.inf).softmax(-1) @ value
        return _project_output(attn, full, gate), local_out
    log_z_l = local_scores.logsumexp(-1)
    del local_scores
    far_scores = scores.masked_fill_(~(causal[:, None] & ~exact), -torch.inf)
    log_z_f = far_scores.logsumexp(-1)
    mass = (log_z_f - log_z_l).sigmoid()
    far_probs = far_scores.softmax(-1)
    full = torch.lerp(local_heads, far_probs @ value, mass.unsqueeze(-1))
    return SampledFarTargets(
        _project_output(attn, full, gate), local_out, log_z_f.transpose(1, 2),
        log_z_l.transpose(1, 2), mass.transpose(1, 2), far_probs,
    )


class _CmixLoRALinear(nn.Module):
    def __init__(self, base, rank, alpha, generator):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        a = torch.empty(rank, base.in_features, device="cpu")
        nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=generator)
        self.lora_A = nn.Parameter(a.to(base.weight))
        self.lora_B = nn.Parameter(base.weight.new_zeros(base.out_features, rank))

    def forward(self, inputs):
        if not torch.is_grad_enabled():
            # Validate the effective weight at the checkpoint dtype.
            return F.linear(inputs, self.merged_weight(), self.base.bias)
        return self.base(inputs) + F.linear(F.linear(inputs, self.lora_A), self.lora_B) * self.scale

    def merged_weight(self):
        return torch.addmm(
            self.base.weight.float(), self.lora_B.float(), self.lora_A.float(), alpha=self.scale,
        ).to(self.base.weight.dtype)

    def merge(self):
        linear = copy(self.base)
        linear._parameters = self.base._parameters.copy()
        linear.weight = nn.Parameter(self.merged_weight(), self.base.weight.requires_grad)
        return linear


def _cmix_adapters(layers, mixers, rank, alpha, selection, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    modules, adapters = [], []
    for index, layer in enumerate(layers):
        if selection == "rwkv" and index not in mixers:
            continue
        # An in-memory conversion shares the MLP with the teacher. Copy the module
        # structure and leave the base weights shared until a best update is merged.
        original = layer.mlp
        mlp = copy(original)
        mlp._modules = original._modules.copy()
        parent, prefix = mlp, f"model.layers.{index}.mlp"
        if hasattr(mlp, "shared_expert"):
            parent = copy(mlp.shared_expert)
            parent._modules = mlp.shared_expert._modules.copy()
            mlp.shared_expert = parent
            prefix += ".shared_expert"
        for name in ("gate_proj", "up_proj", "down_proj"):
            adapter = _CmixLoRALinear(getattr(parent, name), rank, alpha, generator)
            setattr(parent, name, adapter)
            adapters.append((f"{prefix}.{name}", parent, name, adapter))
        modules.append((layer, original, mlp))
    return modules, adapters


def _assign_optimizer_owners(params, groups, world_size):
    """Balance FP32 master and AdamW state across DDP ranks while keeping group 0 on rank 0."""
    if world_size <= 1:
        return [0] * len(params)
    owners = [-1] * len(params)
    loads = [0] * world_size
    index_by_param = {param: idx for idx, param in enumerate(params)}
    if groups and groups[0]["params"]:
        first = index_by_param[groups[0]["params"][0]]
        owners[first] = 0
        loads[0] += params[first].numel()
    for idx in sorted(
        (idx for idx, owner in enumerate(owners) if owner < 0),
        key=lambda idx: -params[idx].numel(),
    ):
        owner = min(range(world_size), key=loads.__getitem__)
        owners[idx] = owner
        loads[owner] += params[idx].numel()
    return owners


@torch.no_grad()
def global_kl_polish(
    source,
    target,
    input_ids,
    *,
    additional_training_ids=(),
    validation_ids=None,
    steps=0,
    lr=DEFAULT_GLOBAL_KL_LR,
    decay_lr_scale=0.075,
    projection_lr_scale=1.0,
    gqa_decay_lr_scale=None,
    gdn_lr_scale: float = 0.0,
    init_gqa_decay=False,
    train_norms=False,
    cmix_lora_rank=0,
    cmix_lora_alpha=None,
    cmix_lora_lr_scale=0.1,
    cmix_lora_layers="all",
    hidden_weight=DEFAULT_GLOBAL_KL_HIDDEN_WEIGHT,
    logit_weight=1.0,
    logit_chunk_size: int = 1024,
    final_hidden_weight=0.0,
    recurrent_weight: float = 0.0,
    recurrent_queries: int = 256,
    kernel_aux_weight: float = 0.0,
    batch_size=2,
    grad_accum_steps: int = 1,
    gradient_checkpointing: bool = False,
    grad_clip=1.0,
    warmup_ratio=0.1,
    validation_interval=None,
    first_validation_step=None,
    abort_on_regression=False,
    target_validation_kl=None,
    seed=42,
    min_gqa_recall=0.0,
    freeze_gqa_recall=False,
    checkpoint=None,
):
    """Fit TimeMix and optional decoder norms and Cmix LoRA to the teacher."""
    if logit_chunk_size < 1 or grad_accum_steps < 1:
        raise ValueError("Global KL chunk size and gradient accumulation steps must be positive")
    positive = target.config.dual_recurrent_state
    if kernel_aux_weight and not positive:
        raise ValueError("Kernel mass supervision requires dual recurrent state")
    if (recurrent_weight > 0 or positive) and recurrent_queries < 1:
        raise ValueError("Global KL recurrent supervision requires at least one query")
    if not math.isfinite(gdn_lr_scale) or gdn_lr_scale < 0:
        raise ValueError("Global KL GDN LR scale must be finite and nonnegative")
    if steps <= 0:
        return {}
    if validation_ids is None:
        count = _validation_count(len(input_ids), 0.1)
        if not count:
            raise ValueError("Global KL requires held-out token sequences")
        input_ids, validation_ids = input_ids[:-count], input_ids[-count:]
    packs = (input_ids, *additional_training_ids)
    if not input_ids.numel() or not validation_ids.numel():
        raise ValueError("Global KL requires nonempty train and validation packs")
    if any(pack.shape[1] != input_ids.shape[1] for pack in additional_training_ids):
        raise ValueError("Global KL training packs must have the same context length")
    training_count = sum(map(len, packs))
    if batch_size < 1 or not 0 <= warmup_ratio <= 1:
        raise ValueError("Global KL requires a positive batch size and warmup ratio in [0, 1]")
    weights = (
        logit_weight, final_hidden_weight, hidden_weight, recurrent_weight, kernel_aux_weight,
    )
    if any(not math.isfinite(weight) or weight < 0 for weight in weights) or not any(weights):
        raise ValueError("Global KL loss weights must be finite, nonnegative, and not all zero")
    if init_gqa_decay and freeze_gqa_recall:
        raise ValueError("Global KL GQA decay initialization requires unfrozen recall parameters")
    if cmix_lora_rank < 0 or cmix_lora_layers not in ("all", "rwkv"):
        raise ValueError("Cmix LoRA requires a nonnegative rank and an all or rwkv layer selection")
    if cmix_lora_alpha is None:
        cmix_lora_alpha = float(cmix_lora_rank)
    if cmix_lora_rank and (
        not math.isfinite(cmix_lora_alpha) or cmix_lora_alpha <= 0
        or not math.isfinite(cmix_lora_lr_scale) or cmix_lora_lr_scale <= 0
    ):
        raise ValueError("Cmix LoRA alpha and LR scale must be finite and positive")
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    effective_batch_size = batch_size * grad_accum_steps
    global_batch = effective_batch_size * world_size
    if validation_interval is None:
        validation_interval = max(1, (training_count + global_batch - 1) // global_batch)
    if validation_interval < 1:
        raise ValueError("Global KL validation interval must be positive")
    if first_validation_step is not None and not 1 <= first_validation_step <= steps:
        raise ValueError("Global KL first validation step must be within the run")
    if gqa_decay_lr_scale is None:
        gqa_decay_lr_scale = 1.0 if init_gqa_decay else decay_lr_scale
    if not math.isfinite(gqa_decay_lr_scale) or gqa_decay_lr_scale < 0:
        raise ValueError("Global KL GQA decay LR scale must be finite and nonnegative")
    device = target.device
    source.to(device).eval()
    target.to(device).eval()
    validation_length = validation_ids.shape[1]
    band_count = min(4, validation_length)
    band_edges = [i * validation_length // band_count for i in range(band_count + 1)]
    band_slices = [slice(start, end) for start, end in zip(band_edges, band_edges[1:])]
    band_lengths = torch.tensor([band.stop - band.start for band in band_slices], device=device)
    mixers = {
        index: layer.tmix
        for index, layer in enumerate(target.model.layers)
        if isinstance(layer.tmix, RwkvAttention)
    }
    gdn_parameters, norm_parameters = [], []
    if gdn_lr_scale or train_norms:
        source_modules = set(source.modules())
        source_parameters = set(source.parameters())

        def trainable_module(parent, name, prefix):
            module = getattr(parent, name)
            if (not source_modules.isdisjoint(module.modules())
                    or not source_parameters.isdisjoint(module.parameters())):
                module = deepcopy(module)
                setattr(parent, name, module)
            return [(f"{prefix}.{key}", param) for key, param in module.named_parameters()]

        for index, layer in enumerate(target.model.layers):
            prefix = f"model.layers.{index}"
            if gdn_lr_scale and index not in mixers:
                gdn_parameters.extend(trainable_module(layer, "tmix", f"{prefix}.tmix"))
            if train_norms:
                for name in ("input_layernorm", "post_attention_layernorm"):
                    norm_parameters.extend(trainable_module(layer, name, f"{prefix}.{name}"))
        if train_norms:
            norm_parameters.extend(trainable_module(target.model, "norm", "model.norm"))
    gqa = {
        index: mixer
        for index, mixer in mixers.items()
        if source.config.layer_types[index] == "full_attention"
    }
    gqa_bank_widths = {
        index: source.model.layers[index].self_attn.o_proj.in_features for index in gqa
    }
    frontend_gqa = {
        index for index, mixer in gqa.items() if isinstance(mixer, HybridSwaRwkvAttention)
    }
    recurrent_starts = {
        i: mixer.recurrent_start
        for i, mixer in gqa.items()
        if i in frontend_gqa and mixer.sliding_window_size > 0
        and (recurrent_weight or mixer.dual_recurrent_state)
    }
    far_generator = (
        torch.Generator(device=device).manual_seed(seed + rank) if recurrent_starts else None
    )
    far_only = not (logit_weight or hidden_weight or final_hidden_weight)
    if far_only and not any(start < input_ids.size(1) for start in recurrent_starts.values()):
        raise ValueError("Far-only Global KL requires far-active training queries")
    recall_at_1024 = "recall_1024_hit_at_1"
    for index, mixer in mixers.items():
        if projection_lr_scale and not (freeze_gqa_recall and index in gqa):
            rebalance_rwkv_gauge(mixer)
    spectra = {}
    if init_gqa_decay:
        for index, mixer in gqa.items():
            logits = torch.linspace(-7.5, -1.5, mixer.head_size, device=device, dtype=torch.float32)
            spectrum = logits.repeat(mixer.num_heads).reshape_as(mixer.w0)
            mixer.w0.copy_(spectrum)
            # Keep the unrounded spectrum in the FP32 optimizer master.
            spectra[f"{index}.w0"] = spectrum
    initial_w0 = {index: mixer.w0.detach().clone() for index, mixer in gqa.items()}

    def gqa_decay_stats():
        stats = {}
        for index, mixer in gqa.items():
            weights = mixer.w0.detach().float()
            delta = (weights - initial_w0[index]).abs()
            stats[index] = {
                "min": weights.min().item(),
                "max": weights.max().item(),
                "mean": weights.mean().item(),
                "changed_channels": delta.count_nonzero().item(),
                "max_abs_delta": delta.max().item(),
            }
        return stats

    # The feature-space recall probe reads shared inputs and independent per-bank outputs.
    recall_inputs = {"x_w", "x_g", "w1", "a1", "g1"}
    recall_rows = {"r_proj.weight", "k_proj.weight", "g_norm.weight", "g_norm.bias"}
    recall_channels = {"w0", "a0", "k_k", "k_a", "w2", "a2", "g2"}
    recall_parameters = recall_inputs | recall_rows | recall_channels | {"r_k"}
    named, bank_0_masks = [], {}
    for index, mixer in mixers.items():
        frozen = {"g2"} if index in frontend_gqa else set()
        if freeze_gqa_recall and index in gqa:
            bank_width = gqa_bank_widths[index]
            frozen = recall_parameters
            if mixer.tmix_hidden_size > bank_width:
                frozen = recall_inputs
                for names, dim, width in (
                    (recall_rows, 0, bank_width),
                    (recall_channels, -1, bank_width),
                    (("r_k",), 0, bank_width // mixer.head_size),
                ):
                    bank_0_masks.update((f"{index}.{name}", (dim, width)) for name in names)
        named.extend(
            (f"{index}.{name}", param)
            for name, param in mixer.named_parameters()
            if name not in frozen
        )
    named.extend(norm_parameters)
    named.extend(gdn_parameters)
    gdn_names = {name for name, _ in gdn_parameters}
    modules, adapters = _cmix_adapters(
        target.model.layers, mixers, cmix_lora_rank, cmix_lora_alpha, cmix_lora_layers, seed,
    ) if cmix_lora_rank else ([], [])
    lora_names = set()
    for prefix, _, _, adapter in adapters:
        for name in ("lora_A", "lora_B"):
            key = f"{prefix}.{name}"
            named.append((key, getattr(adapter, name)))
            lora_names.add(key)
    gqa_decay_names = {f"{index}.{name}" for index in gqa for name in ("w0", "w1", "w2")}
    frontend_native_names = {
        f"{index}.{name}"
        for index in frontend_gqa
        for name in ("g1", "q_norm.weight", "k_norm.weight", "x_r", "x_k", "x_v", "x_g")
    }
    excluded_from_default = gqa_decay_names | frontend_native_names | lora_names | gdn_names
    groups = distill_parameter_groups(
        ((name, param) for name, param in named if name not in excluded_from_default),
        lr,
        decay_lr_scale,
        projection_lr_scale=projection_lr_scale,
    )
    for names, scale in (
        (frontend_native_names, projection_lr_scale), (gqa_decay_names, gqa_decay_lr_scale),
        (gdn_names, gdn_lr_scale), (lora_names, cmix_lora_lr_scale),
    ):
        if names and scale:
            group_params = [param for name, param in named if name in names]
            if group_params:
                groups.append({"params": group_params, "lr": lr * scale})
    groups = [group for group in groups if group["lr"] != 0]
    active = {param for group in groups for param in group["params"]}
    named = [(name, param) for name, param in named if param in active]
    params = [param for _, param in named]
    if not params:
        raise ValueError("Global KL requires trainable TimeMix, norms, or Cmix LoRA")
    best = [param.detach().to(device="cpu", copy=True) for param in params]
    # Keep the shortcut's step size in its original gauge. Condition small key and value
    # projections in the optimizer so the recurrence and the shared v_first keep their scales.
    master_scales = {f"{index}.r_k": mixer.r_scale.float() for index, mixer in mixers.items()}
    if projection_lr_scale:
        for name, param in named:
            if name.endswith((".k_proj.weight", ".v_proj.weight")):
                rms = param.detach().float().square().mean().sqrt().item()
                if 0 < rms < 0.005:
                    master_scales[name] = 0.02 / rms
    scales = [master_scales.get(name) for name, _ in named]
    masks = [bank_0_masks.get(name) for name, _ in named]
    owners = _assign_optimizer_owners(params, groups, world_size)
    masters = [
        nn.Parameter(
            spectra[name] if name in spectra else param.detach().to(torch.float32, copy=True)
        )
        if owner == rank else None
        for (name, param), owner in zip(named, owners, strict=True)
    ]
    for master, scale in zip(masters, scales, strict=True):
        if master is not None and scale is not None:
            master.mul_(scale)
    master_by_param = {
        param: master for param, master in zip(params, masters, strict=True) if master is not None
    }
    owned_groups = [
        {**group, "params": [master_by_param[p] for p in group["params"] if p in master_by_param]}
        for group in groups
    ]
    owned_groups = [group for group in owned_groups if group["params"]]
    owned_masters = [master for master in masters if master is not None]
    optimizer = (
        torch.optim.AdamW(owned_groups, weight_decay=0.0, fused=device.type == "cuda")
        if owned_groups else None
    )
    scheduler = (
        distill_lr_schedule(optimizer, steps, warmup_ratio) if optimizer is not None else None
    )

    enforce_recall = min_gqa_recall is not None and min_gqa_recall > 0

    def recall_metrics():
        if not enforce_recall and not frontend_gqa:
            return {}
        return _on_primary(
            lambda: {
                index: _gqa_recall(mixer, bank_width=gqa_bank_widths[index])
                for index, mixer in gqa.items() if enforce_recall or index in frontend_gqa
            },
            rank=rank, distributed=world_size > 1, device=device,
        )

    def batch_losses(ids, *, training):
        ids = ids.to(device=device, dtype=torch.long)
        capture = not training or hidden_weight > 0
        if not training or not far_only:
            with torch.no_grad():
                teacher, teacher_layers = _decoder_states(source.model, ids, capture=capture)
                teacher = teacher.detach().flatten(0, 1)
                teacher_layers = tuple(h.detach() for h in teacher_layers)
        captured, masses, traces = {}, {}, {}
        errors, energies = [], []
        aux_losses, logz_errors = [], []

        def capture_far(mixer, args, output):
            captured[mixer.layer_idx] = args[0].detach(), output[0]

        def capture_trace(module, args, output):
            traces[module] = output

        def capture_mass(module, args, output):
            masses[module] = output, args[1]

        def supervise_far(layer, *_):
            # The decoder hook runs outside the checkpoint. Keep the sampled graph and
            # release the full TimeMix tensors before the next layer starts.
            mixer = layer.tmix
            index = mixer.layer_idx
            hidden, prediction = captured.pop(index)
            queries = _far_query_positions(
                ids, recurrent_starts[index], recurrent_queries,
                far_generator if training else None,
            )
            rows = torch.arange(len(ids), device=device)[:, None]
            sampled = prediction[rows, queries]
            salient = None
            if mixer.heavy_hitter_slots:
                salient = traces.pop(mixer.heavy_hitter_evictor).mask(queries)
            targets = _sampled_far_targets(
                source.model.layers[index].self_attn, source.model.rotary_emb, hidden,
                queries, mixer.sliding_window_size, mixer.attention_sink_size,
                positive=mixer.dual_recurrent_state,
                salient_mask=salient,
            )
            full, local = targets[:2]
            errors.append((sampled.float() - full.float()).square().sum())
            energies.append((full.float() - local.float()).square().sum())
            if mixer.dual_recurrent_state:
                log_z_f, log_z_l = masses.pop(mixer.kernel_state_mass)
                log_z_f = log_z_f[rows, queries]
                if training:
                    if kernel_aux_weight:
                        aux_losses.append(positive_mass_loss(
                            log_z_f, log_z_l[rows, queries], targets,
                        ))
                else:
                    logz_errors.append((log_z_f - targets.log_z_f).abs().mean() * len(ids))

        # Remove hooks before autograd triggers non-reentrant checkpoint recomputation.
        with ExitStack() as hooks:
            for index, start in recurrent_starts.items():
                if start < ids.size(1) and (not training or recurrent_weight or kernel_aux_weight):
                    layer = target.model.layers[index]
                    if layer.tmix.heavy_hitter_slots:
                        hooks.enter_context(layer.tmix.heavy_hitter_evictor.register_forward_hook(
                            capture_trace,
                        ))
                    if layer.tmix.dual_recurrent_state:
                        hooks.enter_context(layer.tmix.kernel_state_mass.register_forward_hook(
                            capture_mass,
                        ))
                    hooks.enter_context(layer.tmix.register_forward_hook(capture_far))
                    hooks.enter_context(layer.register_forward_hook(supervise_far))
            student, student_layers = _decoder_states(target.model, ids, capture=capture)
        student = student.flatten(0, 1)
        far_totals = far_nmse = aux = None
        if errors:
            far_errors = torch.stack(errors)
            far_totals = torch.stack((far_errors.detach(), torch.stack(energies)), dim=1)
            if logz_errors:
                far_totals = torch.cat((far_totals, torch.stack(logz_errors)[:, None]), dim=1)
            if training and recurrent_weight:
                if world_size > 1:
                    dist.all_reduce(far_totals)
                energy = far_totals[:, 1].clamp_min(1e-8)
                far_nmse = (far_totals[:, 0] / energy).mean()
                # Gradients are averaged over ranks after the global energy reduction.
                far_loss = recurrent_weight * world_size * (far_errors / energy).mean()
            if aux_losses:
                aux_loss = torch.stack(aux_losses).mean()
                aux = aux_loss.detach().clone()
                if world_size > 1:
                    dist.all_reduce(aux)
                    aux.div_(world_size)
        hidden_totals = None
        hidden_gradients = ()
        if capture:
            with torch.no_grad():
                hidden_totals = torch.stack([
                    torch.stack(((s.float() - t.float()).square().sum(), t.float().square().sum()))
                    for s, t in zip(student_layers, teacher_layers, strict=True)
                ])
                if training:
                    if world_size > 1:
                        dist.all_reduce(hidden_totals)
                    energy = hidden_totals[:, 1].clamp_min(
                        1e-12 * teacher_layers[0].numel() * world_size
                    )
                    # The later gradient reduction averages ranks, so compensate for that here.
                    scale = (2 * hidden_weight * world_size / len(student_layers)) / energy
                    hidden_gradients = tuple(
                        ((s.float() - t.float()) * weight).to(s.dtype)
                        for s, t, weight in zip(student_layers, teacher_layers, scale, strict=True)
                    )
                    hidden_totals = (hidden_totals[:, 0] / energy).mean()
            del teacher_layers
        final_nmse = None
        final_gradient = None
        if training and final_hidden_weight > 0:
            with torch.no_grad():
                error = student.float() - teacher.float()
                totals = torch.stack((error.square().sum(), teacher.float().square().sum()))
                if world_size > 1:
                    dist.all_reduce(totals)
                energy = totals[1].clamp_min(1e-12 * teacher.numel() * world_size)
                final_nmse = totals[0] / energy
                final_gradient = (error * (2 * final_hidden_weight * world_size / energy)).to(
                    student.dtype
                )
        token_kl = None
        if not training or logit_weight > 0:
            with torch.no_grad():
                total_tokens = ids.numel()
                token_kl = torch.empty(total_tokens, device=device, dtype=torch.float32)
                logit_gradient = torch.empty_like(student) if training else None
                head_weight = target.lm_head.weight
                for start in range(0, total_tokens, logit_chunk_size):
                    tokens = slice(start, start + logit_chunk_size)
                    teacher_log = source.lm_head(teacher[tokens]).float().log_softmax(-1)
                    teacher_prob = teacher_log.exp()
                    student_log = target.lm_head(student[tokens]).float().log_softmax(-1)
                    token_kl[tokens] = teacher_log.sub_(student_log).mul_(teacher_prob).sum(-1)
                    if training:
                        # Linear bias contributes to the logits but not to their hidden gradient.
                        grad_logits = student_log.exp_().sub_(teacher_prob).mul_(
                            logit_weight / total_tokens
                        )
                        logit_gradient[tokens] = (
                            grad_logits.to(head_weight.dtype) @ head_weight
                        ).to(student.dtype)
                        del grad_logits
                    del teacher_log, teacher_prob, student_log
                if training:
                    if final_gradient is not None:
                        logit_gradient.add_(final_gradient)
                    final_gradient = logit_gradient
        if not training:
            return token_kl.view_as(ids), hidden_totals, far_totals
        outputs = student_layers
        output_gradients = hidden_gradients
        if final_gradient is not None:
            outputs = (student, *outputs)
            output_gradients = (final_gradient, *output_gradients)
        if far_nmse is not None:
            outputs = (*outputs, far_loss)
            output_gradients = (*output_gradients, None)
        if aux is not None:
            outputs = (*outputs, kernel_aux_weight * aux_loss)
            output_gradients = (*output_gradients, None)
        # The frozen native GDN prefix can produce states before any trainable module runs.
        outputs, output_gradients = zip(*(
            (output, grad) for output, grad in zip(outputs, output_gradients, strict=True)
            if output.requires_grad
        ), strict=True)
        gradients = torch.autograd.grad(
            outputs, params, output_gradients, allow_unused=True
        )
        sum_kl = token_kl.sum(dtype=torch.float64) if token_kl is not None else None
        return (sum_kl, final_nmse, hidden_totals, far_nmse, aux), gradients

    def reduce_gradients(losses, step_grads):
        flags = torch.tensor(
            [grad is not None for grad in step_grads], device=device, dtype=torch.float32,
        )
        if world_size > 1:
            if losses[0] is not None:
                flags = torch.cat((flags, losses[0].view(1)))
            dist.all_reduce(flags)
            if losses[0] is not None:
                losses[0].copy_(flags[-1] / world_size)
        for idx, (used, owner, master, scale, mask) in enumerate(
            zip(flags[:len(params)].tolist(), owners, masters, scales, masks, strict=True)
        ):
            grad = step_grads[idx]
            step_grads[idx] = None
            if not used:
                continue
            if world_size > 1:
                if grad is None:
                    grad = torch.zeros_like(params[idx], dtype=torch.float32)
                dist.reduce(grad, dst=owner)
            if owner == rank:
                if world_size > 1:
                    grad.div_(world_size)
                if grad_accum_steps > 1:
                    grad.div_(grad_accum_steps)
                if scale is not None:
                    grad.div_(scale)
                if mask is not None:
                    dim, width = mask
                    grad.narrow(dim, 0, width).zero_()
                master.grad = grad
            del grad
        local_sq = torch.zeros(1, device=device, dtype=torch.float64)
        for master in owned_masters:
            if master.grad is not None:
                local_sq += master.grad.detach().float().square().sum(dtype=torch.float64)
        if world_size > 1:
            dist.all_reduce(local_sq)
        total_norm = local_sq.sqrt().to(torch.float32)
        if not torch.isfinite(total_norm):
            raise RuntimeError("non-finite global KL gradient norm")
        clip_coef = (grad_clip / (total_norm + 1e-6)).clamp(max=1.0)
        if clip_coef.item() < 1.0:
            for master in owned_masters:
                if master.grad is not None:
                    master.grad.mul_(clip_coef)
        return total_norm

    def validation_losses():
        prefix_length = min(512, validation_length)
        total = torch.zeros(len(band_slices) + 1, device=device, dtype=torch.float64)
        hidden = torch.zeros((len(target.model.layers), 2), device=device, dtype=torch.float64)
        far_layers = [i for i, start in recurrent_starts.items() if start < validation_length]
        far = total.new_zeros(len(far_layers), 3 if positive else 2)
        for ids in validation_ids[rank::world_size].split(batch_size):
            if ids.numel():
                values, hidden_totals, far_totals = batch_losses(ids, training=False)
                total[:-1] += torch.stack([
                    values[:, band].sum(dtype=torch.float64) for band in band_slices
                ])
                total[-1] += values[:, :prefix_length].sum(dtype=torch.float64)
                hidden += hidden_totals
                if far_layers:
                    far += far_totals
        if world_size > 1:
            dist.all_reduce(total)
            dist.all_reduce(hidden)
            if far_layers:
                dist.all_reduce(far)
        score = (total[:-1].sum() / validation_ids.numel()).item()
        prefix_kl = (total[-1] / (len(validation_ids) * prefix_length)).item()
        min_energy = 1e-12 * validation_ids.numel() * target.config.hidden_size
        hidden_nmse = (hidden[:, 0] / hidden[:, 1].clamp_min(min_energy)).mean().item()
        if not math.isfinite(score) or not math.isfinite(hidden_nmse):
            raise FloatingPointError("non-finite Global KL validation metric")
        far_metrics = {}
        if far_layers:
            nmse = far[:, 0] / far[:, 1].clamp_min(1e-8)
            if not nmse.isfinite().all():
                raise FloatingPointError("non-finite Global KL validation far NMSE")
            far_metrics = {
                "validation_far_nmse": nmse.mean().item(),
                "validation_far_nmse_by_layer": dict(zip(far_layers, nmse.tolist(), strict=True)),
            }
            if positive:
                mae = far[:, 2] / len(validation_ids)
                if not mae.isfinite().all():
                    raise FloatingPointError("non-finite Global KL validation positive log Z MAE")
                far_metrics.update(
                    validation_pos_logz_mae=mae.mean().item(),
                    validation_pos_logz_mae_by_layer=dict(
                        zip(far_layers, mae.tolist(), strict=True),
                    ),
                )
        means = (total[:-1] / (len(validation_ids) * band_lengths)).tolist()
        bands = [
            {"start": band.start + 1, "end": band.stop, "kl": mean}
            for band, mean in zip(band_slices, means, strict=True)
        ]
        return score, bands, hidden_nmse, prefix_kl, far_metrics

    def save_best():
        if checkpoint is None or rank != 0:
            return
        _save_safetensors(
            Path(checkpoint),
            {
                **{
                    f"{index}.{name}": value
                    for index, mixer in mixers.items()
                    for name, value in mixer.state_dict().items()
                },
                **dict(norm_parameters),
                **dict(gdn_parameters),
                **{f"{prefix}.weight": adapter.merged_weight().cpu()
                   for prefix, _, _, adapter in adapters},
            },
            {
                "step": str(best_step),
                "validation_kl": str(best_kl),
                "validation_kl_by_position": json.dumps(best_bands),
                "validation_kl_first_512": str(best_prefix_kl),
                "validation_hidden_nmse": str(best_hidden),
            },
        )

    best_step = 0
    batches = _training_batches(packs, effective_batch_size, seed, rank=rank, world_size=world_size)
    training_kl = []
    training_final_hidden_nmse = []
    training_hidden_nmse = []
    training_far_nmse = []
    training_pos_aux = []
    training_metrics = (
        ("training_kl", training_kl),
        ("training_final_hidden_nmse", training_final_hidden_nmse),
        ("training_hidden_nmse", training_hidden_nmse),
        ("training_far_nmse", training_far_nmse),
        ("training_pos_aux", training_pos_aux),
    )
    history = []
    original_requires_grad = [(param, param.requires_grad) for param in target.parameters()]
    enable_checkpointing = gradient_checkpointing and not target.is_activation_checkpointing
    failures = {}
    stop_reason = None
    try:
        for layer, _, mlp in modules:
            layer.mlp = mlp
        recall_before = recall_metrics()
        if enforce_recall:
            for index in frontend_gqa:
                require_gqa_acceptance(
                    {recall_at_1024: recall_before[index][recall_at_1024]}, min_gqa_recall,
                )
        before, before_bands, before_hidden, before_prefix_kl, before_far = validation_losses()
        best_far = candidate_far = before_far
        best_kl, best_bands, best_hidden, best_prefix_kl = (
            before, before_bands, before_hidden, before_prefix_kl
        )
        best_recall = recall_candidate = recall_before
        candidate, candidate_bands, candidate_hidden, candidate_prefix_kl = (
            before, before_bands, before_hidden, before_prefix_kl
        )
        decay_before = gqa_decay_stats()
        save_best()
        if rank == 0:
            print(
                f"Global KL before polish validation_kl={before:.8g}, "
                f"validation_hidden_nmse={before_hidden:.8g} across {world_size} ranks, "
                f"KL[0:512]={before_prefix_kl:.8g}, "
                f"bands {[round(band['kl'], 6) for band in before_bands]}, "
                f"{len(params) - len(norm_parameters) - len(gdn_parameters) - len(lora_names)} "
                f"trainable RWKV TimeMix tensors across {len(mixers)} layers, "
                f"{len(gdn_parameters)} trainable native GDN tensors, "
                f"{len(norm_parameters)} trainable decoder norm tensors, "
                f"{len(lora_names)} trainable Cmix LoRA tensors",
                flush=True,
            )
            print(f"Global KL initial GQA w0 {json.dumps(decay_before)}", flush=True)
            if before_far:
                print(f"Global KL initial {json.dumps(before_far)}", flush=True)
            if frontend_gqa and recall_before:
                scores = {i: recall_before[i][recall_at_1024] for i in sorted(frontend_gqa)}
                print(f"Global KL initial frontend Recall@1024 {json.dumps(scores)}", flush=True)
        target.requires_grad_(False)
        for param in params:
            param.requires_grad_(True)
        if enable_checkpointing:
            target.activation_checkpointing_enable(
                activation_checkpointing_kwargs={"use_reentrant": False}
            )
            # Non-reentrant checkpointing can start after the frozen GDN prefix.
            target.disable_input_require_grads()
        for step in range(1, steps + 1):
            losses = [None] * len(weights)
            step_grads = [None] * len(params)
            for ids in next(batches).split(batch_size):
                if gradient_checkpointing:
                    target.train()
                    source.eval()
                try:
                    with torch.enable_grad():
                        micro_losses, gradients = batch_losses(ids, training=True)
                finally:
                    if gradient_checkpointing:
                        target.eval()
                for idx, grad in enumerate(gradients):
                    if grad is not None:
                        if step_grads[idx] is None:
                            step_grads[idx] = grad.detach().float().contiguous()
                        else:
                            step_grads[idx].add_(grad)
                for index, loss in enumerate(micro_losses):
                    if loss is not None:
                        if losses[index] is None:
                            losses[index] = loss
                        else:
                            losses[index].add_(loss)
                del gradients
            if losses[0] is not None:
                losses[0] = (losses[0] / (effective_batch_size * input_ids.shape[1])).float()
            if grad_accum_steps > 1:
                for loss in losses[1:]:
                    if loss is not None:
                        loss.div_(grad_accum_steps)
            grad_norm = reduce_gradients(losses, step_grads)
            weighted_loss = 0.0
            log_metrics = []
            for loss, weight, (name, values) in zip(losses, weights, training_metrics, strict=True):
                if loss is not None:
                    value = loss.item()
                    values.append(value)
                    weighted_loss += weight * value
                    log_metrics.append(f"{name}={value:.8g}")
            if not math.isfinite(weighted_loss):
                raise FloatingPointError("non-finite global KL training loss")
            if rank == 0 and (step == 1 or step % 10 == 0 and step <= 50):
                print(
                    f"Global KL step {step}/{steps} {', '.join(log_metrics)}, "
                    f"grad norm {grad_norm.item():.6g}, lr {scheduler.get_last_lr()[0]:.6g}",
                    flush=True,
                )
            if optimizer is not None:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
            for param, master, owner, scale, mask in zip(
                params, masters, owners, scales, masks, strict=True
            ):
                if owner == rank:
                    value = master if scale is None else master / scale
                    if mask is None:
                        param.copy_(value)
                    else:
                        # Preserve frozen values exactly across the optimizer's gauge conversion.
                        dim, width = mask
                        size = param.size(dim) - width
                        param.narrow(dim, width, size).copy_(value.narrow(dim, width, size))
                if world_size > 1:
                    dist.broadcast(param.data, src=owner)
            if step % validation_interval and step not in (first_validation_step, steps):
                continue
            candidate, candidate_bands, candidate_hidden, candidate_prefix_kl, candidate_far = (
                validation_losses()
            )
            recall_candidate = recall_metrics()
            failures = {}
            for index, metrics in recall_candidate.items():
                if not enforce_recall:
                    continue
                try:
                    if index in frontend_gqa:
                        require_gqa_acceptance(
                            {recall_at_1024: metrics[recall_at_1024]}, min_gqa_recall,
                        )
                        continue
                    require_gqa_acceptance(metrics, min_gqa_recall)
                    previous = recall_before[index]
                    prefix = "bank_0_recall_" if any(
                        name.startswith("bank_0_recall_") for name in previous
                    ) else "recall_"
                    if any(
                        metrics[name] < value
                        for name, value in previous.items()
                        if name.startswith(prefix)
                    ):
                        raise ValueError("recall regressed against the pre-polish model")
                except ValueError as error:
                    failures[index] = str(error)
            decay_stats = gqa_decay_stats()
            frontend_recall = {
                i: metrics[recall_at_1024]
                for i, metrics in recall_candidate.items() if i in frontend_gqa
            }
            history.append({
                "step": step,
                "kl": candidate,
                "kl_by_position": candidate_bands,
                "kl_first_512": candidate_prefix_kl,
                "hidden_nmse": candidate_hidden,
                **({"training_far_nmse": training_far_nmse[-1]} if training_far_nmse else {}),
                **candidate_far,
                "gqa_w0": decay_stats,
                **({"frontend_recall_at_1024": frontend_recall} if frontend_recall else {}),
                "recall_failures": failures,
            })
            if candidate < best_kl and not failures:
                best_step, best_kl, best_recall = step, candidate, recall_candidate
                best_bands, best_hidden = candidate_bands, candidate_hidden
                best_prefix_kl = candidate_prefix_kl
                best_far = candidate_far
                for snapshot, param in zip(best, params, strict=True):
                    snapshot.copy_(param)
                save_best()
            if rank == 0:
                print(
                    f"Global KL step {step}/{steps} validation_kl={candidate}, "
                    f"validation_hidden_nmse={candidate_hidden:.8g}, "
                    f"KL[0:512]={candidate_prefix_kl:.8g}, "
                    f"bands {[round(band['kl'], 6) for band in candidate_bands]}, "
                    f"best {best_kl:.8g} at step {best_step}, "
                    f"recall failures {json.dumps(failures)}",
                    flush=True,
                )
                print(f"Global KL step {step}/{steps} GQA w0 {json.dumps(decay_stats)}", flush=True)
                if candidate_far:
                    print(f"Global KL step {step}/{steps} {json.dumps(candidate_far)}", flush=True)
                if frontend_recall:
                    print(
                        f"Global KL step {step}/{steps} frontend Recall@1024 "
                        f"{json.dumps(frontend_recall)}",
                        flush=True,
                    )
            if abort_on_regression and candidate > before:
                stop_reason = "validation_regression"
            elif target_validation_kl is not None and best_kl < target_validation_kl:
                stop_reason = "validation_target"
            if stop_reason:
                break
    finally:
        target.eval()
        if enable_checkpointing:
            target.activation_checkpointing_disable()
        for param, enabled in original_requires_grad:
            param.requires_grad_(enabled)
        for param, snapshot in zip(params, best, strict=True):
            param.copy_(snapshot)
        for layer, original, _ in modules:
            layer.mlp = original
        if best_step:
            for _, parent, name, adapter in adapters:
                setattr(parent, name, adapter.merge())
            for layer, _, mlp in modules:
                layer.mlp = mlp
    return {
        "validation_kl_before": before,
        "validation_kl_before_by_position": before_bands,
        "validation_kl_candidate": candidate,
        "validation_kl_after": best_kl,
        "validation_kl_after_by_position": best_bands,
        "validation_kl_first_512_before": before_prefix_kl,
        "validation_kl_first_512_candidate": candidate_prefix_kl,
        "validation_kl_first_512_after": best_prefix_kl,
        "validation_hidden_nmse_before": before_hidden,
        "validation_hidden_nmse_candidate": candidate_hidden,
        "validation_hidden_nmse_after": best_hidden,
        **{f"{name}_before": value for name, value in before_far.items()},
        **{f"{name}_candidate": value for name, value in candidate_far.items()},
        **{f"{name}_after": value for name, value in best_far.items()},
        "gqa_w0_before": decay_before,
        "best_step": best_step,
        "stop_reason": stop_reason,
        "validation_history": history,
        "world_size": world_size,
        "batch_size_per_rank": batch_size,
        "grad_accum_steps": grad_accum_steps,
        "gradient_checkpointing": gradient_checkpointing,
        "training_sequences": training_count,
        "validation_sequences": len(validation_ids),
        "training_context_length": input_ids.shape[1],
        "validation_context_length": validation_ids.shape[1],
        "lr": lr,
        "decay_lr_scale": decay_lr_scale,
        "projection_lr_scale": projection_lr_scale,
        "gqa_decay_lr_scale": gqa_decay_lr_scale,
        "gdn_lr_scale": gdn_lr_scale,
        "init_gqa_decay": init_gqa_decay,
        "train_norms": train_norms,
        "cmix_lora_rank": cmix_lora_rank,
        "cmix_lora_alpha": cmix_lora_alpha,
        "cmix_lora_lr_scale": cmix_lora_lr_scale,
        "cmix_lora_layers": cmix_lora_layers,
        "logit_weight": logit_weight,
        "logit_chunk_size": logit_chunk_size,
        "final_hidden_weight": final_hidden_weight,
        "hidden_weight": hidden_weight,
        "recurrent_weight": recurrent_weight,
        "recurrent_queries": recurrent_queries,
        "kernel_aux_weight": kernel_aux_weight,
        "warmup_ratio": warmup_ratio,
        "seed": seed,
        "freeze_gqa_recall": freeze_gqa_recall,
        "training_kl": training_kl,
        "training_final_hidden_nmse": training_final_hidden_nmse,
        "training_hidden_nmse": training_hidden_nmse,
        "training_far_nmse": training_far_nmse,
        "training_pos_aux": training_pos_aux,
        "accepted": best_step > 0,
        "recall_before": recall_before,
        "recall_after": best_recall,
        "recall_candidate": recall_candidate,
        "recall_failures": failures,
    }


def _save_conversion(model, report, output):
    output.mkdir(parents=True, exist_ok=True)
    if model is not None:
        model.save_pretrained(output, max_shard_size="5GB")
    (output / "surgery_report.json").write_text(json.dumps(report, indent=2) + "\n")


@torch.no_grad()
def generation_smoke_test(model, tokenizer, *, max_new_tokens=128):
    prompts = (
        "What is 2 + 2? Answer in one sentence.",
        "Name the capital of France. Answer with the city name.",
        "Write one sentence that describes a sunset.",
    )
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    eos = [eos] if isinstance(eos, int) else eos
    records = []
    for prompt in prompts:
        encoded = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors="pt",
            return_dict=True,
        )
        ids = encoded["input_ids"].to(model.device)
        generated = model.generate(
            ids,
            use_cache=True,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos,
            pad_token_id=tokenizer.pad_token_id,
            attention_mask=encoded["attention_mask"].to(model.device),
        )[0, ids.shape[1] :].tolist()
        answer = tokenizer.decode(generated, skip_special_tokens=True)
        records.append(
            {
                "prompt": prompt,
                "output": answer,
                "generated_tokens": len(generated),
                "finish_reason": "eos" if generated and generated[-1] in eos else "length",
            }
        )
    return records


def _gather_math_sequences(hidden, count, rank, world_size):
    # Round-robin shards become rows in the original order after interleaving.
    rows = math.ceil(count / world_size)
    local = hidden.new_zeros((rows, *hidden.shape[1:]))
    local[:len(hidden)].copy_(hidden)
    gathered = [torch.empty_like(local) for _ in range(world_size)] if rank == 0 else None
    dist.gather(local, gather_list=gathered, dst=0)
    if gathered is not None:
        return torch.stack(gathered, dim=1).flatten(0, 1)[:count]


def _on_primary(run, *, rank, distributed, device):
    if not distributed:
        return run()
    result = [None, None]
    failure = None
    if rank == 0:
        try:
            result[0] = run()
        except Exception as error:
            failure = error
            result[1] = f"{type(error).__name__}: {error}"
    dist.broadcast_object_list(result, src=0, device=device)
    if failure is not None:
        raise failure
    if result[1] is not None:
        raise RuntimeError(f"Rank 0 failed: {result[1]}")
    return result[0]


@torch.no_grad()
def _calibrate_kernel_states(source, target, ids, *, sequences=32, steps=192):
    """Propagate detached student inputs one layer at a time on rank zero."""
    config = target.config
    if not config.dual_recurrent_state:
        raise ValueError("Kernel state calibration requires dual recurrent state")
    start = config.sliding_window_size + config.attention_sink_size + config.heavy_hitter_slots
    if ids.size(1) <= start or not len(ids) or sequences < 1:
        raise ValueError("Positive calibration requires long sequences with far-active queries")
    device = target.device
    distributed = dist.is_initialized() and dist.get_world_size() > 1
    rank = dist.get_rank() if distributed else 0
    banks = {
        i: layer.tmix for i, layer in enumerate(target.model.layers)
        if isinstance(layer.tmix, HybridSwaRwkvAttention) and layer.tmix.dual_recurrent_state
    }

    def fit():
        generator = torch.Generator(device=device).manual_seed(0)
        docs = ids[:sequences].to(device=device, dtype=torch.long).split(1)
        states = [(target.model.embed_tokens(doc).cpu(), None) for doc in docs]
        metrics = {}
        for i, layer in enumerate(target.model.layers):
            if i in banks:
                mixer = banks[i]

                def samples():
                    for hidden, first in states:
                        hidden = hidden.to(device)
                        first = None if first is None else first.to(device)
                        inputs = layer.input_layernorm(hidden)
                        queries = _far_query_positions(inputs, start, 64, generator)
                        frontend = salient = None
                        if mixer.heavy_hitter_slots:
                            pos = torch.arange(inputs.size(1), device=device)[None]
                            frontend = mixer._frontend_inputs(
                                inputs, pos, first, return_salience=True,
                            )
                            salient = frontend[-1].trace.mask(queries)
                        teacher = _sampled_far_targets(
                            source.model.layers[i].self_attn, source.model.rotary_emb, inputs,
                            queries, mixer.sliding_window_size, mixer.attention_sink_size,
                            positive=True,
                            salient_mask=salient,
                        )
                        yield inputs, first, queries, teacher, frontend

                metrics[i] = calibrate_kernel_state(mixer, samples(), steps=steps)
                print(f"Positive bank layer {i} {json.dumps(metrics[i])}", flush=True)
                if i == max(banks):
                    break
            for j, (hidden, first) in enumerate(states):
                out, next_first = layer(
                    hidden.to(device), None if first is None else first.to(device),
                )
                states[j] = (out.cpu(), None if next_first is None else next_first.cpu())
        return metrics

    metrics = _on_primary(fit, rank=rank, distributed=distributed, device=device)
    if distributed:
        for mixer in banks.values():
            for name, parameter in mixer.named_parameters():
                if name.startswith("kernel_state_"):
                    dist.broadcast(parameter, src=0)
    return metrics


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
    math_calibration_sequences=128,
    validation_fraction=None,
    intra_steps=None,
    block_steps=None,
    cache=None,
    polish=None,
    intra_config=None,
    block_config=None,
    resume=False,
    min_gqa_recall=None,
    keep_gdn: bool = False,
    preserve_native_gdn_precision: bool = False,
    gqa_tmix_hidden_size: int | None = None,
    gqa_head_size: int | None = None,
    gqa_gate_low_rank_dim: int | None = None,
    gqa_decay_low_rank_dim: int | None = None,
    gqa_a_low_rank_dim: int | None = None,
    gqa_qk_norm: bool = False,
    gqa_rope: bool = False,
    sliding_window_size: int = 0,
    attention_sink_size: int = 0,
    recurrent_agqa_rank: int = 0,
    recurrent_on_eviction: bool = False,
    recurrent_rope: bool = True,
    recurrent_shortcut: bool = True,
    recurrent_q_rank: int = 0,
    recurrent_write_gate: bool = False,
    recurrent_router_stats: bool = False,
    recurrent_readout_rank: int = 0,
    dual_recurrent_state: bool = False,
    heavy_hitter_slots: int = 0,
    calibrate_kernel_state: bool = False,
    kernel_state_calibration_seqs: int = 32,
    gqa_static_init=False,
    global_kl_steps=0,
    global_kl_lr=DEFAULT_GLOBAL_KL_LR,
    global_kl_options=None,
    tokenizer=None,
):
    """Convert a loaded teacher and return (model, report), or (None, report) in audit mode."""
    if mode not in ("audit", "init_only", "full"):
        raise ValueError(f"unknown conversion mode {mode!r}")
    if mode == "full" and calibration_ids is None:
        raise ValueError("full conversion requires calibration token IDs")
    if block_steps is None and block_config is None:
        block_steps = 1
    device = torch.device(device or source.device)
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    distributed = world_size > 1

    def on_primary(run):
        return _on_primary(run, rank=rank, distributed=distributed, device=device)

    mixed_precision = device.type == "cuda" and source.dtype == torch.bfloat16
    source.to("cpu" if offload_source_layers else device).eval()
    variant = detect_variant(source.config)
    config = Qwen35RWKVConfig(
        source.config,
        keep_gdn=keep_gdn,
        preserve_native_gdn_precision=preserve_native_gdn_precision,
        gqa_tmix_hidden_size=gqa_tmix_hidden_size,
        gqa_head_size=gqa_head_size,
        gqa_gate_low_rank_dim=gqa_gate_low_rank_dim,
        gqa_decay_low_rank_dim=gqa_decay_low_rank_dim,
        gqa_a_low_rank_dim=gqa_a_low_rank_dim,
        gqa_qk_norm=gqa_qk_norm,
        gqa_rope=gqa_rope,
        sliding_window_size=sliding_window_size,
        attention_sink_size=attention_sink_size,
        recurrent_agqa_rank=recurrent_agqa_rank,
        recurrent_on_eviction=recurrent_on_eviction,
        recurrent_rope=recurrent_rope,
        recurrent_shortcut=recurrent_shortcut,
        recurrent_q_rank=recurrent_q_rank,
        recurrent_write_gate=recurrent_write_gate,
        recurrent_router_stats=recurrent_router_stats,
        recurrent_readout_rank=recurrent_readout_rank,
        dual_recurrent_state=dual_recurrent_state,
        heavy_hitter_slots=heavy_hitter_slots,
    )
    frontend = config.gqa_frontend_kwargs()
    config.rwkv_config.update(decay_scale=decay_scale, wkv_mode=wkv_mode)
    for layer_config in config.rwkv_layer_configs:
        if layer_config is not None:
            layer_config.update(decay_scale=decay_scale, wkv_mode=wkv_mode)
    if math_calibration_sequences < 1:
        raise ValueError("math_calibration_sequences must be positive")
    target = None
    if mode != "audit":
        # The original Cmix, norms, embedding and head are installed directly.
        with torch.device("meta"):
            target = Qwen35RWKVForCausalLM(config)
        target.model.embed_tokens = source.model.embed_tokens
        target.model.norm = source.model.norm
        target.lm_head = source.lm_head

    output = Path(output_dir) if output_dir is not None else None
    if resume and (mode != "full" or output is None):
        raise ValueError("resume requires full conversion with an output directory")
    if resume and distributed:
        dist.barrier()
    if cache is not None and distributed:
        cache = copy(cache)
        cache.rank = rank
    if global_kl_steps and mode != "full":
        raise ValueError("Global KL requires full conversion")
    rotary = source.model.rotary_emb.to(device)
    if calibration_ids is None:
        calibration_ids = torch.randint(
            config.vocab_size, (2, 8), generator=torch.Generator().manual_seed(42)
        )
    elif calibration_ids.dtype == torch.uint32:
        calibration_ids = calibration_ids.long()
    batch_size = (block_config or intra_config or DistillConfig()).batch_size
    intra_batch_size = intra_config.batch_size if intra_config else batch_size
    distill_config = intra_config or block_config
    if validation_fraction is None:
        validation_fraction = (
            distill_config.val_fraction if mode == "full" and distill_config else 0
        )
    if not 0 <= validation_fraction < 1:
        raise ValueError("validation_fraction must be in [0, 1)")
    count = _validation_count(len(calibration_ids), validation_fraction)
    train_count = len(calibration_ids) - count
    math_count = min(train_count, math_calibration_sequences)
    if not math_count:
        raise ValueError("conversion requires at least one calibration sequence")
    shard_rank, shard_size = (0, 1) if mode == "audit" else (rank, world_size)
    local_train_count = len(range(shard_rank, train_count, shard_size))
    train = slice(None, local_train_count)
    math_train = slice(None, len(range(shard_rank, math_count, shard_size)))
    validation = slice(local_train_count, None)
    gqa_stages = _homotopy_steps(
        1 if intra_steps is None else intra_steps,
        epoch_training=intra_steps is None and intra_config is not None,
    )
    conversion_key = hashlib.sha256(calibration_ids.cpu().contiguous().numpy().tobytes())
    conversion_key.update(
        json.dumps(
            {
                "source": source.config.to_dict(),
                "shape": list(calibration_ids.shape),
                "decay_scale": decay_scale,
                "wkv_mode": wkv_mode,
                "keep_gdn": keep_gdn,
                "gqa_static_init": gqa_static_init,
                "min_gqa_recall": min_gqa_recall,
                "rwkv_layer_configs": config.rwkv_layer_configs,
                "math_calibration_sequences": math_count,
                "validation_sequences": count,
                "intra_config": asdict(intra_config) if intra_config else intra_steps,
                "gqa_intra_stages": gqa_stages,
                "block_config": asdict(block_config) if block_config else block_steps,
                "block_loss": "downstream_norm",
                "mixed_precision": mixed_precision,
            } | ({"gqa_frontend": frontend} if frontend else {}),
            sort_keys=True,
            default=str,
        ).encode()
    )
    conversion_key = conversion_key.hexdigest()
    local_ids = calibration_ids
    if distributed and mode != "audit":
        local_ids = torch.cat((
            calibration_ids[rank:train_count:world_size],
            calibration_ids[train_count + rank::world_size],
        ))
    teacher_hidden = source.model.embed_tokens(
        local_ids.to(source.model.embed_tokens.weight.device)
    ).to(device)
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
    report = {
        "variant": asdict(variant),
        "mode": mode,
        "layers": [],
        "training_sequences": train_count,
        "math_calibration_sequences": math_count,
        "validation_sequences": count,
        "keep_gdn": keep_gdn,
        "gqa_init": "static" if gqa_static_init else "11823",
    }
    if mode == "full":
        report["min_gqa_recall"] = min_gqa_recall
    restoring = resume

    for index, source_layer in enumerate(source.model.layers):
        source_layer.to(device)
        if mixed_precision:
            _configure_moe_experts_impl(source_layer)
        gdn = source.config.layer_types[index] == "linear_attention"
        mixer = source_layer.linear_attn if gdn else source_layer.self_attn
        next_teacher = teacher_hidden
        if len(teacher_hidden):
            next_teacher = torch.cat([
                source_layer(hidden, position_embeddings, None if gdn else causal, position_ids)
                for hidden in teacher_hidden.split(batch_size)
            ])
        entry = {"index": index, "source_tmix": source.config.layer_types[index]}
        retained = not config.is_rwkv_layer(index)
        if retained:
            entry["retained"] = True
        else:
            mixer_config = config.get_rwkv_config(index)
            surgeon = (
                GDN2RWKVSurgeon(target_config=mixer_config)
                if gdn
                else GQA2RWKVSurgeon(
                    target_config=mixer_config, min_recall=min_gqa_recall,
                    dynamic_init=not gqa_static_init, frontend_kwargs=frontend,
                )
            )
            normalized = source_layer.input_layernorm(teacher_hidden)
        if mode == "audit":
            if not retained:
                audit = on_primary(
                    lambda: surgeon.step5_collect_metrics(mixer, None, normalized[math_train])
                )
                entry["errors"] = [audit.to_dict()]
        else:
            layer = target.model.layers[index]
            layer.mlp, cmix = IdentityCmixSurgeon().run(
                source_layer.mlp, mode="init_only", strict=True
            )
            layer.input_layernorm = source_layer.input_layernorm
            layer.post_attention_layernorm = source_layer.post_attention_layernorm
            layer.mlp.requires_grad_(False)
            layer.input_layernorm.requires_grad_(False)
            layer.post_attention_layernorm.requires_grad_(False)
            checkpoint = output / "layers" / f"layer_{index:02d}.safetensors" if output else None

            def fit_block(candidate, cached_hidden, cached_first):
                h = student_hidden if cached_hidden is None else cached_hidden.to(teacher_hidden)
                f = first if cached_first is None else cached_first.to(teacher_hidden)
                layer.tmix = candidate
                if mixed_precision:
                    apply_mixed_precision(layer.tmix)
                if not gdn:
                    rebalance_rwkv_gauge(layer.tmix)
                if block_config is None and not distributed:
                    return [(None, next_teacher)], lambda _: layer(h, f)[0]
                pairs = (
                    [((h[train], None if f is None else f[train]), next_teacher[train])]
                    if local_train_count else []
                )
                val_pairs = (
                    [
                        (
                            (h[validation], None if f is None else f[validation]),
                            next_teacher[validation],
                        )
                    ]
                    if count
                    else []
                )
                return pairs, lambda inputs: layer(*inputs)[0], val_pairs

            if retained:
                layer.tmix = mixer.requires_grad_(False)
            elif restoring and checkpoint.is_file():
                spec = surgeon.step0_load_architecture(mixer)
                layer.tmix = spec.target
                if mixed_precision:
                    apply_mixed_precision(layer.tmix)
                entry = _load_layer(checkpoint, layer.tmix, conversion_key)
                spec.target_contract.check(layer.tmix, layer.tmix.state_dict()).assert_complete(
                    f"resumed layer {index}"
                )
                if not gdn and min_gqa_recall is not None:
                    metrics = entry.get("gqa_recall")
                    if metrics is None:
                        metrics = on_primary(lambda: _gqa_recall(
                            layer.tmix, verify_reference=True, bank_width=mixer.o_proj.in_features,
                        ))
                        entry["gqa_recall"] = metrics
                    require_gqa_acceptance(metrics, min_gqa_recall)
            else:
                restoring = False
                if rank == 0 and output is not None:
                    print(f"Converting layer {index:02d} {entry['source_tmix']}", flush=True)
                math_hidden = normalized[math_train]
                student_inputs = layer.input_layernorm(student_hidden[math_train])
                absorb_kwargs = {
                    "v_first": None if first is None else first[math_train],
                    "batch_size": batch_size,
                }
                def initialize_math(source, spec, calibration):
                    calibration = _gather_math_sequences(calibration, math_count, rank, world_size)

                    def initialize():
                        state = surgeon.step1_math_init(source, spec, calibration)
                        # The scaffold's fitted buffers are nonpersistent.
                        buffers.update({
                            name: value.contiguous()
                            for name, value in state.module.named_buffers(recurse=False)
                        })
                        shapes = {
                            name: (value.shape, value.dtype) for name, value in buffers.items()
                        }
                        return state.assigned_keys, state.reports, shapes

                    buffers = {}
                    assigned, reports, shapes = on_primary(initialize)
                    scaffold = surgeon.scaffold_type(source, spec.target)
                    for name, (shape, dtype) in shapes.items():
                        if rank != 0:
                            buffers[name] = torch.empty(shape, dtype=dtype, device=device)
                        dist.broadcast(buffers[name], src=0)
                        setattr(scaffold, name, buffers[name])
                    for tensor in spec.target.state_dict().values():
                        dist.broadcast(tensor, src=0)
                    return SurgeryState(scaffold, assigned, reports=reports)

                def absorb_math(state, source, calibration, **kwargs):
                    calibration = _gather_math_sequences(calibration, math_count, rank, world_size)
                    for name in ("v_first", "reference_calibration"):
                        if kwargs.get(name) is not None:
                            kwargs[name] = _gather_math_sequences(
                                kwargs[name], math_count, rank, world_size,
                            )
                    reports = on_primary(lambda: surgeon.step3_absorb_error(
                        state, source, calibration, **kwargs,
                    ).reports)
                    candidate = state.module.canonical
                    for tensor in candidate.state_dict().values():
                        dist.broadcast(tensor, src=0)
                    return SurgeryState(candidate, state.assigned_keys, "absorb_error", reports)

                if (
                    mode == "init_only" and not gdn
                    and mixer_config.tmix_hidden_size > mixer.o_proj.in_features
                ):
                    absorb_kwargs["reference_calibration"] = math_hidden
                loss_fn = None
                layer_block_config = block_config
                if mode == "full" and (block_steps or block_config is not None):
                    next_norm = (
                        source.model.layers[index + 1].input_layernorm
                        if index + 1 < config.num_hidden_layers else source.model.norm
                    )
                    next_norm.to(device).requires_grad_(False)
                    loss_fn = _downstream_norm_block_loss(next_norm)
                    if not gdn:
                        layer_block_config = replace(
                            block_config or DistillConfig(val_fraction=0.0),
                            full_rate_decay=("w0", "w1", "w2"),
                        )
                layer.tmix, result = surgeon.run(
                    mixer,
                    math_hidden,
                    mode=mode,
                    warn=False,
                    stages=[] if gdn else gqa_stages,
                    batch_iter=normalized[train].split(intra_batch_size)
                    if intra_config or distributed else None,
                    val_iter=normalized[validation].split(intra_batch_size)
                    if count or distributed else None,
                    absorb_calibration=student_inputs,
                    absorb_kwargs=absorb_kwargs,
                    metric_calibration=normalized[validation if count else math_train],
                    intra_config=intra_config,
                    block_config=layer_block_config,
                    cache=cache,
                    block_forward=fit_block,
                    block_loss_fn=loss_fn,
                    block_steps=block_steps,
                    target_block=layer,
                    sharded=distributed,
                    math_init=initialize_math if distributed else None,
                    absorb_error=absorb_math if distributed else None,
                )
                del math_hidden, student_inputs, absorb_kwargs
                check = result.progress["final"]
                if allow_incomplete and rank == 0:
                    check.warn_if_incomplete(f"layer {index}")
                elif not allow_incomplete:
                    check.assert_complete(f"layer {index}")
                entry["progress"] = {
                    stage: _progress(value) for stage, value in result.progress.items()
                }
                entry["cmix"] = _progress(cmix.progress["final"])
                entry["errors"] = [value.to_dict() for value in result.reports]
                if not gdn and (keep_gdn or min_gqa_recall is not None):
                    entry["gqa_recall"] = on_primary(lambda: _gqa_recall(
                        layer.tmix, verify_reference=True, bank_width=mixer.o_proj.in_features,
                    ))
                    if min_gqa_recall is not None:
                        try:
                            require_gqa_acceptance(entry["gqa_recall"], min_gqa_recall)
                        except ValueError as error:
                            raise ValueError(f"Layer {index:02d} {error}") from error

            if not retained:
                del normalized
            if len(student_hidden):
                pairs = [
                    layer(hidden, None if first is None else first[start : start + batch_size])
                    for start, hidden in zip(
                        range(0, len(student_hidden), batch_size),
                        student_hidden.split(batch_size),
                        strict=True,
                    )
                ]
                student_hidden = torch.cat([hidden for hidden, _ in pairs])
                if pairs[0][1] is not None:
                    first = torch.cat([value for _, value in pairs])
                del pairs
            elif first is None and not retained:
                first = student_hidden.new_empty(
                    (*student_hidden.shape[:2], layer.tmix.tmix_hidden_size)
                )
            if not retained and entry["errors"][-1]["stage"] != "block":
                measured = validation if count else slice(None)
                block = ErrorReport.from_tensors(
                    "block", student_hidden[measured], next_teacher[measured], prefix="block_",
                    distributed=distributed,
                )
                entry["errors"].append(block.to_dict())
                if rank == 0 and mode == "full" and checkpoint is not None:
                    _save_layer(checkpoint, layer.tmix, entry, conversion_key)
                if rank == 0 and output is not None:
                    print(
                        f"Layer {index:02d} {entry['source_tmix']} "
                        f"block NMSE {block.metrics['block_nmse']:.8g}",
                        flush=True,
                    )
            if cache is not None:
                cache.store(student_hidden, v_first=first)
                cache.advance()
            if offload_source_layers:
                layer.cpu()
        report["layers"].append(entry)
        teacher_hidden = next_teacher
        if offload_source_layers:
            source_layer.cpu()
    if offload_source_layers:
        rotary.cpu()
    if target is not None:
        target.eval()
        if mixed_precision:
            apply_mixed_precision(target)
        if keep_gdn and count:
            source.model.norm.to(device)
            source.lm_head.to(device)
            teacher = source.model.norm(teacher_hidden[validation]).flatten(0, 1)
            student = target.model.norm(student_hidden[validation]).flatten(0, 1)
            totals = torch.zeros(2, device=device, dtype=torch.float64)
            totals[1] = len(teacher)
            for start in range(0, len(teacher), 256):
                expected, actual = teacher[start:start + 256], student[start:start + 256]
                teacher_log = source.lm_head(expected).float().log_softmax(-1)
                student_log = target.lm_head(actual).float().log_softmax(-1)
                totals[0] += (teacher_log.exp() * (teacher_log - student_log)).sum(
                    dtype=torch.float64,
                )
            if distributed:
                dist.all_reduce(totals)
            kl, tokens = totals.tolist()
            report["validation_kl"] = kl / tokens
            if offload_source_layers:
                source.model.norm.cpu()
                source.lm_head.cpu()
        if mode == "full" and polish is not None:
            with torch.enable_grad():
                polish(source, target)
        if calibrate_kernel_state:
            report["kernel_state_calibration"] = _calibrate_kernel_states(
                source.to(device), target.to(device), calibration_ids[:train_count],
                sequences=kernel_state_calibration_seqs,
            )
        if global_kl_steps:
            if not count:
                raise ValueError("Global KL requires a held-out calibration split")
            options = {"batch_size": batch_size, **(global_kl_options or {})}
            report["global_kl"] = global_kl_polish(
                source,
                target,
                calibration_ids[:train_count],
                validation_ids=calibration_ids[train_count:],
                steps=global_kl_steps,
                lr=global_kl_lr,
                min_gqa_recall=min_gqa_recall if min_gqa_recall is not None else 0.0,
                **options,
            )
    if output is not None:
        on_primary(lambda: _save_conversion(target, report, output))
    if target is not None and mode == "full" and tokenizer is not None:
        def generate():
            target.to(device)
            return generation_smoke_test(target, tokenizer)

        report["generation"] = on_primary(generate)
        if rank == 0 and output is not None:
            (output / "surgery_report.json").write_text(json.dumps(report, indent=2) + "\n")
    if distributed:
        dist.barrier()
    return target, report


def _load_calibration_tokens(path, *, count=None, length=None):
    if path.suffix == ".pt":
        ids = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(ids, dict):
            ids = ids["input_ids"]
    elif path.suffix == ".bin":
        metadata = json.loads(path.with_suffix(".json").read_text())
        rows, context = metadata["rows"], metadata["context"]
        dtype = np.dtype("<u4")
        if (
            metadata.get("dtype", "<u4") != "<u4"
            or rows < 1
            or context < 1
            or path.stat().st_size != rows * context * dtype.itemsize
        ):
            raise ValueError(f"Packed token metadata does not match the binary file: {path}")
        # Copy-on-write provides a writable tensor view without modifying the corpus.
        ids = torch.from_numpy(np.memmap(path, dtype=dtype, mode="c", shape=(rows, context)))
    else:
        ids = load_file(path)["input_ids"]
    if length is not None and length > ids.shape[1]:
        tokens = ids.numel() // length * length
        ids = ids.reshape(-1)[:tokens].reshape(-1, length)
    return ids[:count, :length]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("audit", "init_only", "full"), default="init_only")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--offload-source-layers", action="store_true")
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--keep-gdn", action="store_true")
    parser.add_argument("--gqa-tmix-hidden-size", type=int)
    parser.add_argument("--gqa-head-size", type=int)
    parser.add_argument("--gqa-gate-low-rank-dim", type=int)
    parser.add_argument("--gqa-decay-low-rank-dim", type=int)
    parser.add_argument("--gqa-a-low-rank-dim", type=int)
    parser.add_argument("--gqa-qk-norm", action="store_true")
    parser.add_argument("--gqa-rope", action="store_true")
    parser.add_argument("--sliding-window-size", type=int, default=0)
    parser.add_argument("--attention-sink-size", type=int, default=0)
    parser.add_argument("--recurrent-agqa-rank", type=int, default=0)
    parser.add_argument("--recurrent-on-eviction", action="store_true")
    parser.add_argument("--recurrent-rope", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--recurrent-shortcut", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--recurrent-q-rank", type=int, default=0)
    parser.add_argument("--recurrent-write-gate", action="store_true")
    parser.add_argument("--recurrent-router-stats", action="store_true")
    parser.add_argument("--recurrent-readout-rank", type=int, default=0)
    parser.add_argument("--dual-recurrent-state", action="store_true")
    parser.add_argument("--heavy-hitter-slots", type=int, default=0)
    parser.add_argument("--calibrate-kernel-state", action="store_true")
    parser.add_argument("--kernel-state-calibration-seqs", type=int, default=32)
    parser.add_argument("--gqa-static-init", action="store_true",
                        help="Use static GQA decay and erase for the Stage 1 baseline")
    parser.add_argument("--decay-scale", type=float, default=8.0)
    parser.add_argument("--wkv-mode", choices=("fp32io16", "fp16"), default="fp32io16")
    parser.add_argument(
        "--calibration-tokens", type=Path,
        help="Packed token IDs in .pt, .safetensors, or <u4 .bin with JSON metadata",
    )
    parser.add_argument("--calibration-count", type=int)
    parser.add_argument("--math-calibration-sequences", type=int, default=128)
    parser.add_argument("--context-length", type=int)
    parser.add_argument("--intra-steps", type=int)
    parser.add_argument("--block-steps", type=int)
    parser.add_argument("--intra-epochs", type=int, default=1)
    parser.add_argument("--block-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--intra-batch-size", type=int)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--decay-lr-scale", type=float, default=0.02)
    parser.add_argument("--projection-lr-scale", type=float, default=0.1)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument(
        "--min-gqa-recall", type=float,
        help="Layerwise recall threshold (default 0.9); opt-in for standalone Global KL",
    )
    parser.add_argument("--global-kl-steps", type=int, default=0)
    parser.add_argument("--global-kl-lr", type=float, default=DEFAULT_GLOBAL_KL_LR)
    parser.add_argument("--global-kl-decay-lr-scale", type=float, default=0.075)
    parser.add_argument("--global-kl-projection-lr-scale", type=float, default=1.0)
    parser.add_argument("--global-kl-kernel-aux-weight", type=float, default=0.0)
    parser.add_argument("--global-kl-recurrent-weight", type=float, default=0.0,
                        help="Weight on projected recurrent correction NMSE")
    parser.add_argument("--global-kl-recurrent-queries", type=int, default=256,
                        help="Query positions with active recurrent memory sampled per document")
    parser.add_argument("--global-kl-gdn-lr-scale", type=float, default=0.0,
                        help="LR multiplier for retained native GDN TimeMix (zero freezes it)")
    parser.add_argument(
        "--global-kl-gqa-decay-lr-scale", type=float,
        help="LR multiplier for GQA w0, w1, and w2; defaults to 1.0 when initialized in this run",
    )
    parser.add_argument(
        "--global-kl-init-gqa-decay", action="store_true",
        help="Initialize GQA w0 logits from -7.5 to -1.5 within each head",
    )
    parser.add_argument(
        "--global-kl-logit-weight", type=float, default=1.0,
        help="Weight of logit KL in training; zero skips both vocabulary projections in training",
    )
    parser.add_argument("--global-kl-logit-chunk-size", type=int, default=1024,
                        help="Maximum tokens per vocabulary projection chunk")
    parser.add_argument(
        "--global-kl-final-hidden-weight", type=float, default=0.0,
        help="Weight of the final normalized hidden-state NMSE in the training objective",
    )
    parser.add_argument(
        "--global-kl-hidden-weight", type=float, default=DEFAULT_GLOBAL_KL_HIDDEN_WEIGHT,
        help="Weight of the mean decoder-layer NMSE in the training objective",
    )
    parser.add_argument(
        "--global-kl-train-norms", action="store_true",
        help="Also train decoder input, post-attention, and final norms",
    )
    parser.add_argument("--global-kl-cmix-lora-rank", type=int, default=0)
    parser.add_argument("--global-kl-cmix-lora-alpha", type=float)
    parser.add_argument("--global-kl-cmix-lora-lr-scale", type=float, default=0.1)
    parser.add_argument("--global-kl-cmix-lora-layers", choices=("all", "rwkv"), default="all")
    parser.add_argument("--global-kl-batch-size", type=int, default=2, help="Sequences per GPU")
    parser.add_argument("--global-kl-grad-accum-steps", type=int, default=1,
                        help="Micro-batches per Global KL optimizer update")
    parser.add_argument("--global-kl-gradient-checkpointing", action="store_true",
                        help="Recompute decoder activations during Global KL backward")
    parser.add_argument("--global-kl-warmup-ratio", type=float, default=0.1)
    parser.add_argument("--global-kl-validation-interval", type=int)
    parser.add_argument("--global-kl-first-validation-step", type=int,
                        help="Validate at this step in addition to the regular interval")
    parser.add_argument("--global-kl-abort-on-regression", action="store_true",
                        help="Stop if held-out KL exceeds the initial checkpoint's KL")
    parser.add_argument("--global-kl-target-validation-kl", type=float,
                        help="Stop when the best held-out KL falls below this value")
    parser.add_argument("--global-kl-seed", type=int, default=42)
    parser.add_argument("--global-kl-freeze-gqa-recall", action="store_true")
    parser.add_argument(
        "--global-kl-from", type=Path, help="Polish an existing checkpoint under torchrun or Python"
    )
    parser.add_argument(
        "--global-kl-restore-source-gdn-precision", action="store_true",
        help="Restore original FP32 values for frozen native GDN decay and gated norm weights",
    )
    parser.add_argument(
        "--global-kl-training-tokens", type=Path, action="append", default=[],
        help="Additional training packs for --global-kl-from (repeatable)",
    )
    parser.add_argument(
        "--global-kl-validation-tokens", type=Path,
        help="Held-out pack for --global-kl-from, with an independent context length",
    )
    parser.add_argument("--global-kl-validation-context-length", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.global_kl_restore_source_gdn_precision and (
        not args.global_kl_from or args.global_kl_gdn_lr_scale
    ):
        parser.error("Restoring source GDN precision requires --global-kl-from with frozen GDN")
    if args.global_kl_logit_chunk_size < 1:
        parser.error("--global-kl-logit-chunk-size must be positive")
    if args.heavy_hitter_slots < 0:
        parser.error("--heavy-hitter-slots must be nonnegative")
    if args.recurrent_readout_rank < 0:
        parser.error("--recurrent-readout-rank must be nonnegative")
    if not 0 <= args.global_kl_recurrent_weight < math.inf:
        parser.error("--global-kl-recurrent-weight must be finite and nonnegative")
    if not 0 <= args.global_kl_kernel_aux_weight < math.inf:
        parser.error("--global-kl-kernel-aux-weight must be finite and nonnegative")
    if args.kernel_state_calibration_seqs < 1:
        parser.error("--kernel-state-calibration-seqs must be positive")
    if args.global_kl_recurrent_queries < 1 and (
        args.global_kl_recurrent_weight or args.global_kl_kernel_aux_weight
    ):
        parser.error("--global-kl-recurrent-queries must be positive with recurrent supervision")
    if args.global_kl_grad_accum_steps < 1:
        parser.error("--global-kl-grad-accum-steps must be positive")
    if not math.isfinite(args.global_kl_gdn_lr_scale) or args.global_kl_gdn_lr_scale < 0:
        parser.error("--global-kl-gdn-lr-scale must be finite and nonnegative")
    initialized = dist.is_initialized()
    world_size = dist.get_world_size() if initialized else int(os.environ.get("WORLD_SIZE", "1"))
    launch_distributed = world_size > 1 and not initialized
    if launch_distributed and (args.mode == "audit" or not args.device.startswith("cuda")):
        parser.error("torchrun requires CUDA and a conversion or Global KL run")
    if args.global_kl_from:
        needs_tokens = (
            args.global_kl_steps or args.calibrate_kernel_state or args.dual_recurrent_state
        )
        if needs_tokens and not args.calibration_tokens:
            parser.error(
                "--global-kl-from requires tokens for KL steps or kernel state calibration"
            )
        if not needs_tokens and not args.heavy_hitter_slots:
            parser.error(
                "--global-kl-from requires KL steps, kernel state calibration or heavy-hitter slots"
            )
    separate_packs = (
        args.global_kl_training_tokens or args.global_kl_validation_tokens
        or args.global_kl_validation_context_length is not None
    )
    if separate_packs and not args.global_kl_from:
        parser.error("Separate Global KL token packs require --global-kl-from")
    if not 0 <= args.val_fraction < 1:
        parser.error("--val-fraction must be in [0, 1)")
    if world_size > 1 and args.device.startswith("cuda") and "LOCAL_RANK" in os.environ:
        args.device = f"cuda:{os.environ['LOCAL_RANK']}"
        torch.cuda.set_device(args.device)
    try:
        if launch_distributed:
            dist.init_process_group("nccl", device_id=torch.device(args.device))
        rank = dist.get_rank() if dist.is_initialized() else 0
        _run_conversion(args, parser, rank)
        if world_size > 1:
            dist.barrier()
    finally:
        if launch_distributed and dist.is_initialized():
            dist.destroy_process_group()


def _run_conversion(args, parser, rank):
    if rank != 0:
        transformers_logging.disable_progress_bar()
    global_options = dict(
        batch_size=args.global_kl_batch_size,
        grad_accum_steps=args.global_kl_grad_accum_steps,
        gradient_checkpointing=args.global_kl_gradient_checkpointing,
        decay_lr_scale=args.global_kl_decay_lr_scale,
        projection_lr_scale=args.global_kl_projection_lr_scale,
        gqa_decay_lr_scale=args.global_kl_gqa_decay_lr_scale,
        gdn_lr_scale=args.global_kl_gdn_lr_scale,
        init_gqa_decay=args.global_kl_init_gqa_decay,
        train_norms=args.global_kl_train_norms,
        cmix_lora_rank=args.global_kl_cmix_lora_rank,
        cmix_lora_alpha=args.global_kl_cmix_lora_alpha,
        cmix_lora_lr_scale=args.global_kl_cmix_lora_lr_scale,
        cmix_lora_layers=args.global_kl_cmix_lora_layers,
        logit_weight=args.global_kl_logit_weight,
        logit_chunk_size=args.global_kl_logit_chunk_size,
        final_hidden_weight=args.global_kl_final_hidden_weight,
        hidden_weight=args.global_kl_hidden_weight,
        recurrent_weight=args.global_kl_recurrent_weight,
        kernel_aux_weight=args.global_kl_kernel_aux_weight,
        recurrent_queries=args.global_kl_recurrent_queries,
        warmup_ratio=args.global_kl_warmup_ratio,
        validation_interval=args.global_kl_validation_interval,
        first_validation_step=args.global_kl_first_validation_step,
        abort_on_regression=args.global_kl_abort_on_regression,
        target_validation_kl=args.global_kl_target_validation_kl,
        seed=args.global_kl_seed,
        freeze_gqa_recall=args.global_kl_freeze_gqa_recall,
        checkpoint=args.output / "global_kl_best.safetensors",
    )

    dtype = torch.bfloat16 if "cuda" in args.device else torch.float32
    restore_gdn = args.global_kl_restore_source_gdn_precision
    source = load_source(
        args.source, dtype=dtype, preserve_gdn_precision=restore_gdn or args.keep_gdn,
        device=None if args.offload_source_layers else args.device,
    )
    if not args.offload_source_layers:
        source.to(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.source)
    ids = None
    if args.calibration_tokens:
        ids = _load_calibration_tokens(
            args.calibration_tokens, count=args.calibration_count, length=args.context_length
        )
    elif args.mode == "full" and not args.global_kl_from:
        ids = build_packed_sequences(
            tokenizer, count=args.calibration_count or 8, context_length=args.context_length or 64
        ).input_ids
    if args.global_kl_from:
        if not args.global_kl_steps:
            validation_ids = None
        elif args.global_kl_validation_tokens:
            validation_ids = _load_calibration_tokens(
                args.global_kl_validation_tokens, length=args.global_kl_validation_context_length,
            )
        else:
            count = _validation_count(len(ids), args.val_fraction)
            if not count:
                parser.error("Global KL requires a held-out validation split")
            ids, validation_ids = ids[:-count], ids[-count:]
        additional_training_ids = tuple(
            _load_calibration_tokens(path, length=ids.shape[1])
            for path in args.global_kl_training_tokens
        )
        target = _load_global_kl_target(
            args.global_kl_from, source.to(args.device), args.device, dtype,
            restore_gdn=restore_gdn,
            recurrent_readout_rank=args.recurrent_readout_rank,
            dual_recurrent_state=args.dual_recurrent_state,
            heavy_hitter_slots=args.heavy_hitter_slots,
        )
        calibration = None
        if args.calibrate_kernel_state or (
            args.dual_recurrent_state
            and not Qwen35RWKVConfig.from_pretrained(args.global_kl_from).dual_recurrent_state
        ):
            calibration = _calibrate_kernel_states(
                source, target, ids, sequences=args.kernel_state_calibration_seqs,
            )
        result = global_kl_polish(
            source,
            target,
            ids,
            additional_training_ids=additional_training_ids,
            validation_ids=validation_ids,
            steps=args.global_kl_steps,
            lr=args.global_kl_lr,
            min_gqa_recall=args.min_gqa_recall,
            **global_options,
        )
        if rank == 0:
            report_path = args.global_kl_from / "surgery_report.json"
            report = json.loads(report_path.read_text()) if report_path.is_file() else {}
            if calibration is not None:
                report["kernel_state_calibration"] = calibration
            if result:
                report["global_kl"] = result
            _save_conversion(target, report, args.output)
            tokenizer.save_pretrained(args.output)
        return
    cache = (
        LastLayerCache(args.output / "calibration_cache", rank)
        if (args.mode == "full" and args.offload_source_layers)
        else None
    )
    intra_config = DistillConfig(
        epochs=args.intra_epochs,
        batch_size=args.intra_batch_size or args.batch_size,
        lr=args.lr,
        decay_lr_scale=args.decay_lr_scale,
        projection_lr_scale=args.projection_lr_scale,
        val_fraction=args.val_fraction,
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
        math_calibration_sequences=args.math_calibration_sequences,
        validation_fraction=args.val_fraction if args.mode != "audit" else None,
        intra_steps=args.intra_steps,
        block_steps=args.block_steps,
        intra_config=intra_config,
        block_config=replace(intra_config, epochs=args.block_epochs, batch_size=args.batch_size),
        resume=args.resume,
        min_gqa_recall=0.9 if args.mode == "full" and args.min_gqa_recall is None
        else args.min_gqa_recall,
        keep_gdn=args.keep_gdn,
        preserve_native_gdn_precision=args.keep_gdn,
        gqa_tmix_hidden_size=args.gqa_tmix_hidden_size,
        gqa_head_size=args.gqa_head_size,
        gqa_gate_low_rank_dim=args.gqa_gate_low_rank_dim,
        gqa_decay_low_rank_dim=args.gqa_decay_low_rank_dim,
        gqa_a_low_rank_dim=args.gqa_a_low_rank_dim,
        gqa_qk_norm=args.gqa_qk_norm,
        gqa_rope=args.gqa_rope,
        sliding_window_size=args.sliding_window_size,
        attention_sink_size=args.attention_sink_size,
        recurrent_agqa_rank=args.recurrent_agqa_rank,
        recurrent_on_eviction=args.recurrent_on_eviction,
        recurrent_rope=args.recurrent_rope,
        recurrent_shortcut=args.recurrent_shortcut,
        recurrent_q_rank=args.recurrent_q_rank,
        recurrent_write_gate=args.recurrent_write_gate,
        recurrent_router_stats=args.recurrent_router_stats,
        recurrent_readout_rank=args.recurrent_readout_rank,
        dual_recurrent_state=args.dual_recurrent_state,
        heavy_hitter_slots=args.heavy_hitter_slots,
        calibrate_kernel_state=args.calibrate_kernel_state,
        kernel_state_calibration_seqs=args.kernel_state_calibration_seqs,
        gqa_static_init=args.gqa_static_init,
        global_kl_steps=args.global_kl_steps,
        global_kl_lr=args.global_kl_lr,
        global_kl_options=global_options,
        tokenizer=tokenizer,
        cache=cache,
    )
    if rank == 0 and target is not None:
        tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    main()
