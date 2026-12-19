"""Qwen3.5 text decoder with canonical RWKV-7 TimeMix."""

import json
from copy import copy
from pathlib import Path
from re import escape

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedConfig, PreTrainedModel
from transformers.generation import GenerationMixin
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5GatedDeltaNet,
    Qwen3_5MLP,
    Qwen3_5RMSNorm,
)
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeExperts,
    Qwen3_5MoeGatedDeltaNet,
    Qwen3_5MoeRMSNorm,
    Qwen3_5MoeSparseMoeBlock,
)
from transformers.models.rwkv.configuration_rwkv import RwkvConfig
from transformers.models.rwkv.generation_rwkv import _capture_graph
from transformers.models.rwkv.modeling_rwkv import RwkvAttention, RwkvCache
from transformers.utils.deprecation import deprecate_kwarg

from any2rwkv.tmix.base import (
    GaugeRwkvAttention,
    HybridSwaRwkvAttention,
    HybridSwaState,
    initialize_controls,
    rwkv_forward,
    rwkv_reference,
)

from .presets import detect_variant

_GDN_FP32_PARAMETERS = ("A_log", "norm.weight")


def _configure_moe_experts_impl(model):
    if not hasattr(torch, "_grouped_mm"):
        return
    for module in model.modules():
        if (
            isinstance(module, Qwen3_5MoeExperts)
            and module.gate_up_proj.is_cuda
            and module.gate_up_proj.dtype == torch.bfloat16
            and module.hidden_dim % 16 == 0
            and module.intermediate_dim % 16 == 0
        ):
            module.config._experts_implementation = "grouped_mm"


def _mixed_precision_dtype(name, compute_dtype, *, preserve_native_gdn_precision=False):
    if preserve_native_gdn_precision and name.rpartition(".tmix.")[2] in _GDN_FP32_PARAMETERS:
        return torch.float32
    *_, parent, leaf = name.split(".") if "." in name else ("", name)
    if parent in (
        "input_layernorm", "post_attention_layernorm", "g_norm", "q_norm", "k_norm",
        "recurrent_router", "recurrent_k_down", "recurrent_k_up", "recurrent_v_down",
        "recurrent_v_up", "recurrent_write_gate",
    ) or name in ("model.norm.weight", "norm.weight"):
        return torch.float32
    if ".kernel_state_" in f".{name}" or leaf.startswith("x_") or leaf in {
        "w0", "w1", "w2", "a0", "a1", "a2", "v0", "v1", "v2", "k_k", "k_a", "r_k", "r_scale",
        "recurrent_q_down", "recurrent_q_up", "recurrent_router_stats",
        "recurrent_readout_a", "recurrent_readout_c", "recurrent_readout_b",
    }:
        return torch.float32
    return compute_dtype


@torch.no_grad()
def apply_mixed_precision(model, compute_dtype=torch.bfloat16):
    """Keep RWKV controls and decoder norms in FP32 with low-precision projections."""
    preserve_gdn = False
    if isinstance(model, _Qwen35RWKVPreTrainedModel):
        model.config.mixed_precision_dtype = str(compute_dtype).removeprefix("torch.")
        preserve_gdn = getattr(model.config, "preserve_native_gdn_precision", False)
    for name, parameter in model.named_parameters():
        parameter.data = parameter.data.to(
            _mixed_precision_dtype(name, compute_dtype, preserve_native_gdn_precision=preserve_gdn)
        )
    for module in model.modules():
        if isinstance(module, GaugeRwkvAttention):
            module.r_scale = module.r_scale.float()
    if compute_dtype == torch.bfloat16:
        _configure_moe_experts_impl(model)
    return model


class Qwen35RWKVConfig(PreTrainedConfig):
    model_type = "qwen3_5_rwkv"

    def __init__(
        self,
        source_config=None,
        rwkv_config=None,
        variant=None,
        rwkv_layer_configs=None,
        tmix_types: list[str] | None = None,
        keep_gdn: bool = False,
        gqa_tmix_hidden_size: int | None = None,
        gqa_head_size: int | None = None,
        gqa_gate_low_rank_dim: int | None = None,
        gqa_decay_low_rank_dim: int | None = None,
        gqa_a_low_rank_dim: int | None = None,
        gqa_qk_norm: bool = False,
        gqa_rope: bool = False,
        sliding_window_size: int = 0,
        attention_sink_size: int = 0,
        gqa_num_kv_heads: int | None = None,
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
        **kwargs,
    ):
        super().__init__(**kwargs)
        if source_config is None:
            source_config = Qwen3_5TextConfig()
        if not isinstance(source_config, dict):
            source_config = source_config.to_dict()
        source_config = source_config.get("text_config", source_config)
        self.source_config = source_config
        self.gqa_qk_norm = gqa_qk_norm
        self.gqa_rope = gqa_rope
        self.sliding_window_size = sliding_window_size
        self.attention_sink_size = attention_sink_size
        self.gqa_num_kv_heads = gqa_num_kv_heads
        self.recurrent_agqa_rank = recurrent_agqa_rank
        self.recurrent_on_eviction = recurrent_on_eviction
        self.recurrent_rope = recurrent_rope
        self.recurrent_shortcut = recurrent_shortcut
        self.recurrent_q_rank = recurrent_q_rank
        self.recurrent_write_gate = recurrent_write_gate
        self.recurrent_router_stats = recurrent_router_stats
        self.recurrent_readout_rank = recurrent_readout_rank
        self.dual_recurrent_state = dual_recurrent_state
        self.heavy_hitter_slots = heavy_hitter_slots
        if min(sliding_window_size, attention_sink_size) < 0:
            raise ValueError("GQA window and sink sizes must be nonnegative")
        if recurrent_agqa_rank < 0:
            raise ValueError("recurrent_agqa_rank must be nonnegative")
        if recurrent_q_rank < 0:
            raise ValueError("recurrent_q_rank must be nonnegative")
        if recurrent_readout_rank < 0:
            raise ValueError("recurrent_readout_rank must be nonnegative")
        geometry = detect_variant(source_config)
        self.variant = geometry.kind if variant is None else variant
        self.vocab_size = source_config["vocab_size"]
        self.hidden_size = source_config["hidden_size"]
        self.num_hidden_layers = source_config["num_hidden_layers"]
        self.max_position_embeddings = source_config["max_position_embeddings"]
        self.initializer_range = source_config.get("initializer_range", 0.02)
        self.tie_word_embeddings = source_config.get("tie_word_embeddings", False)
        self.use_cache = source_config.get("use_cache", True)
        for name in ("bos_token_id", "eos_token_id", "pad_token_id"):
            setattr(self, name, kwargs.get(name, source_config.get(name)))
        source_types = source_config["layer_types"]
        if tmix_types is None:
            tmix_types = [
                "linear_attention" if keep_gdn and kind == "linear_attention" else "rwkv"
                for kind in source_types
            ]
        self.tmix_types = list(tmix_types)
        if len(self.tmix_types) != self.num_hidden_layers or any(
            kind != "rwkv" and (kind != "linear_attention" or source_kind != kind)
            for kind, source_kind in zip(self.tmix_types, source_types, strict=True)
        ):
            raise ValueError("TimeMix types must be RWKV or match a native linear attention layer")
        self.keep_gdn = "linear_attention" in self.tmix_types
        shared_config = rwkv_config is not None
        if shared_config:
            if isinstance(rwkv_config, dict):
                rwkv_config = RwkvConfig.from_dict(rwkv_config)
            rwkv_config = rwkv_config.to_dict()
        if rwkv_layer_configs is not None and len(rwkv_layer_configs) != self.num_hidden_layers:
            raise ValueError("Provide one TimeMix config entry per decoder layer")
        defaults = rwkv_config
        if defaults is None:
            defaults = RwkvConfig(
                vocab_size=self.vocab_size,
                hidden_size=self.hidden_size,
                num_hidden_layers=self.num_hidden_layers,
                tmix_hidden_size=geometry.tmix_hidden_size,
                head_size=128,
                decay_scale=8.0,
                gate_low_rank_dim=geometry.tmix_hidden_size,
                decay_low_rank_dim=geometry.gdn_value_heads * 8,
                a_low_rank_dim=geometry.gdn_value_heads * 2,
            ).to_dict()
        gqa_overrides = {
            key: value
            for key, value in {
                "tmix_hidden_size": gqa_tmix_hidden_size,
                "head_size": gqa_head_size,
                "gate_low_rank_dim": gqa_gate_low_rank_dim,
                "decay_low_rank_dim": gqa_decay_low_rank_dim,
                "a_low_rank_dim": gqa_a_low_rank_dim,
            }.items()
            if value is not None
        }
        frontend = self.gqa_frontend_kwargs()
        if rwkv_layer_configs is None and (
            not shared_config or self.keep_gdn or gqa_overrides or frontend
        ):
            gqa_width = source_config["num_attention_heads"] * source_config["head_dim"]
            gqa_base = defaults if shared_config else defaults | {
                "head_size": source_config["head_dim"],
                "tmix_hidden_size": gqa_width if self.keep_gdn or frontend
                else geometry.tmix_hidden_size,
                "gate_low_rank_dim": gqa_width if self.keep_gdn or frontend
                else geometry.tmix_hidden_size,
            }
            gqa_config = gqa_base | gqa_overrides
            if (
                gqa_tmix_hidden_size is not None
                and gqa_tmix_hidden_size > gqa_width
                and gqa_gate_low_rank_dim is None
            ):
                gqa_config["gate_low_rank_dim"] = gqa_width
            gdn_config = defaults if shared_config else defaults | {
                "head_size": 128,
                "gate_low_rank_dim": 2 * geometry.tmix_hidden_size,
            }
            rwkv_layer_configs = [
                None if kind == "linear_attention"
                else gdn_config if source_kind == "linear_attention" else gqa_config
                for kind, source_kind in zip(self.tmix_types, source_types, strict=True)
            ]
        if rwkv_layer_configs is not None:
            if any(
                (cfg is None) != (kind == "linear_attention")
                for kind, cfg in zip(self.tmix_types, rwkv_layer_configs, strict=True)
            ):
                raise ValueError("Only native linear attention layers use a null RWKV config")
            rwkv_layer_configs = [
                RwkvConfig.from_dict(cfg).to_dict() if isinstance(cfg, dict)
                else cfg.to_dict() if cfg is not None else None
                for cfg in rwkv_layer_configs
            ]
            if rwkv_config is None:
                rwkv_config = next((cfg for cfg in rwkv_layer_configs if cfg is not None), defaults)
            if any(
                cfg is not None and cfg["tmix_hidden_size"] != rwkv_config["tmix_hidden_size"]
                for cfg in rwkv_layer_configs
            ):
                raise ValueError("RWKV layers must share a TimeMix width for the value residual")
        self.rwkv_config = defaults if rwkv_config is None else rwkv_config
        self.rwkv_layer_configs = rwkv_layer_configs
        if frontend and any(
            (cfg := self.get_rwkv_config(index)).head_size != source_config["head_dim"]
            or cfg.num_attention_heads != source_config["num_attention_heads"]
            for index, kind in enumerate(source_types) if kind == "full_attention"
        ):
            raise ValueError("The GQA frontend requires one bank with the source head geometry")

    def gqa_frontend_kwargs(self):
        if self.heavy_hitter_slots < 0:
            raise ValueError("heavy_hitter_slots must be nonnegative")
        if self.heavy_hitter_slots and (
            self.sliding_window_size <= 0 or not self.recurrent_on_eviction
        ):
            raise ValueError(
                "heavy_hitter_slots requires sliding_window_size > 0 and recurrent_on_eviction"
            )
        if self.dual_recurrent_state and self.sliding_window_size <= 0:
            raise ValueError("dual_recurrent_state requires a positive sliding_window_size")
        if not (
            self.gqa_qk_norm or self.gqa_rope
            or self.sliding_window_size or self.attention_sink_size
            or self.recurrent_agqa_rank or self.recurrent_on_eviction
            or not self.recurrent_rope or not self.recurrent_shortcut
            or self.recurrent_q_rank or self.recurrent_write_gate or self.recurrent_router_stats
            or self.recurrent_readout_rank
        ):
            return {}
        # Default conversions retain the frontend fingerprint used by resumable checkpoints.
        frontend = {
            "qk_norm": self.gqa_qk_norm,
            "rope_config": self.source_config if self.gqa_rope else None,
            "sliding_window_size": self.sliding_window_size,
            "attention_sink_size": self.attention_sink_size,
            "recurrent_agqa_rank": self.recurrent_agqa_rank,
            "norm_eps": self.source_config.get("rms_norm_eps", 1e-6),
            "num_kv_heads": (
                self.gqa_num_kv_heads if self.gqa_num_kv_heads is not None
                else self.source_config.get(
                    "num_key_value_heads", self.source_config["num_attention_heads"],
                )
            ),
        }
        if self.recurrent_on_eviction or not self.recurrent_rope or not self.recurrent_shortcut:
            frontend.update(
                recurrent_on_eviction=self.recurrent_on_eviction,
                recurrent_rope=self.recurrent_rope,
                recurrent_shortcut=self.recurrent_shortcut,
            )
        if self.recurrent_q_rank:
            frontend["recurrent_q_rank"] = self.recurrent_q_rank
        if self.recurrent_write_gate:
            frontend["recurrent_write_gate"] = True
        if self.recurrent_router_stats:
            frontend["recurrent_router_stats"] = True
        if self.recurrent_readout_rank:
            frontend["recurrent_readout_rank"] = self.recurrent_readout_rank
        if self.dual_recurrent_state:
            frontend["dual_recurrent_state"] = True
        if self.heavy_hitter_slots:
            frontend["heavy_hitter_slots"] = self.heavy_hitter_slots
        return frontend

    @classmethod
    def get_config_dict(cls, pretrained_model_name_or_path, **kwargs):
        config, unused = super().get_config_dict(pretrained_model_name_or_path, **kwargs)
        if (
            config.get("gqa_num_kv_heads") is not None or kwargs.get("gqa_num_kv_heads") is not None
            or not any(
                config.get(name)
                for name in (
                    "gqa_qk_norm", "gqa_rope", "sliding_window_size", "attention_sink_size",
                )
            )
        ):
            return config, unused
        directory = Path(pretrained_model_name_or_path) / kwargs.get("subfolder", "")
        if not directory.is_dir():
            return config, unused
        source = config["source_config"]
        heads = source["num_attention_heads"]
        if source.get("num_key_value_heads", heads) == heads:
            return config, unused
        first_gqa = next(
            (i for i, kind in enumerate(source["layer_types"]) if kind == "full_attention"), None,
        )
        if first_gqa is None:
            return config, unused
        # Older frontend checkpoints kept the teacher config with expanded K/V projections.
        key = f"model.layers.{first_gqa}.tmix.k_proj.weight"
        weights = directory / "model.safetensors"
        index = directory / "model.safetensors.index.json"
        if not weights.is_file() and index.is_file():
            shard = json.loads(index.read_text())["weight_map"].get(key)
            if shard is not None:
                weights = directory / shard
        if weights.is_file():
            with safe_open(weights, framework="pt") as tensors:
                expanded_rows = heads * source["head_dim"]
                if key in tensors.keys() and tensors.get_slice(key).get_shape()[0] == expanded_rows:
                    config["gqa_num_kv_heads"] = heads
        return config, unused

    def get_source_config(self):
        cls = Qwen3_5MoeTextConfig if self.variant == "moe" else Qwen3_5TextConfig
        return cls.from_dict(self.source_config)

    def get_rwkv_config(self, layer_idx=None):
        configs = self.rwkv_layer_configs
        config = (
            configs[layer_idx]
            if configs is not None and layer_idx is not None
            else self.rwkv_config
        )
        return None if config is None else RwkvConfig.from_dict(config)

    def is_rwkv_layer(self, layer_idx):
        return self.tmix_types[layer_idx] == "rwkv"


_EMPTY_FRONTEND = {"sink_pos": -1, "win_pos": -1, "sal_pos": -1, "sal_score": -1.0}


class Qwen35RWKVCache(RwkvCache):
    """Provide the pinned cache operations with each layer's configuration."""

    def __init__(self, config):
        shared = config.get_rwkv_config()
        shared.num_hidden_layers = config.num_hidden_layers
        super().__init__(shared)
        self.swa_states = {}
        # Eager forwards, resets and beam reordering can replace captured buffers.
        self._state_version = 0
        views = []
        for index in range(config.num_hidden_layers):
            if not config.is_rwkv_layer(index):
                views.append(None)
                continue
            # All views share the layer tensors, recurrent handles and kernel metadata.
            view = copy(self)
            view.config = config.get_rwkv_config(index)
            if config.dual_recurrent_state and (
                config.source_config["layer_types"][index] == "full_attention"
            ):
                # Only the recurrent pool doubles. Projections and v_first retain H heads.
                view.config.num_attention_heads *= 2
                view.config.wkv_mode = "fp32io16"
            view._layer_views = None
            views.append(view)
        self._layer_views = views
        # The inherited clone and detach methods reconstruct the cache with self.config.
        self.config = config

    def for_layer(self, layer_idx):
        view = None if self._layer_views is None else self._layer_views[layer_idx]
        return self if view is None else view

    def layer_states(self, layer_idx, hidden_states, **kwargs):
        return RwkvCache.layer_states(self.for_layer(layer_idx), layer_idx, hidden_states, **kwargs)

    def recurrent_metadata(self, flash_rwkv2, batch_size, sequence_length, device):
        if sequence_length != 1:
            return super().recurrent_metadata(flash_rwkv2, batch_size, sequence_length, device)
        # Static ticket validation synchronizes even on the first decode step.
        # One token per row makes both active counts equal to the batch size.
        key = (device, batch_size, 1, torch.cuda.current_stream(device).cuda_stream)
        if key not in self._inference_metadata:
            offsets = torch.arange(batch_size + 1, dtype=torch.int32, device=device)
            rows = offsets[:-1]
            active = offsets[-1:]
            ticket = flash_rwkv2.prepare_tmix_wkv7_recurrent_metadata(
                offsets, rows, state_pool_size=batch_size, token_capacity=batch_size,
                sequence_capacity=batch_size, max_seqlen_capacity=1,
                num_active_tokens=active, num_active_sequences=active,
            )
            self._inference_metadata[key] = (offsets, rows, 1, ticket)
        return self._inference_metadata[key]

    def advance(self, num_tokens, batch_size, device):
        self._state_version += 1
        self._seen_tokens += num_tokens
        if self._stream_lengths is None:
            self._stream_lengths = torch.full(
                (batch_size,), self._seen_tokens, dtype=torch.long, device=device,
            )
        else:
            self._stream_lengths.add_(num_tokens)

    def copy_frontend_rows(self, prefix, indices, batch):
        for layer, state in prefix.swa_states.items():
            if layer not in self.swa_states:
                self.swa_states[layer] = HybridSwaState(*(
                    tensor.new_full(
                        (batch, *tensor.shape[1:]), _EMPTY_FRONTEND.get(name, 0),
                    )
                    for name, tensor in zip(state._fields, state, strict=True)
                ))
            for target, source in zip(self.swa_states[layer], state, strict=True):
                target.index_copy_(0, indices, source)

    def _copy(self, *, detach):
        copied = super()._copy(detach=detach)
        for layer, state in self.swa_states.items():
            copied.swa_states[layer] = HybridSwaState(*(
                (tensor.detach() if detach else tensor).clone() for tensor in state
            ))
        return copied

    def reset(self, batch_indices=None):
        self._state_version += 1
        super().reset(batch_indices)
        if batch_indices is None:
            self.swa_states.clear()
        else:
            for layer, state in self.swa_states.items():
                self.swa_states[layer] = HybridSwaState(*(
                    tensor.index_fill(0, batch_indices.to(tensor.device),
                                      _EMPTY_FRONTEND.get(name, 0))
                    for name, tensor in zip(state._fields, state, strict=True)
                ))

    def batch_repeat_interleave(self, repeats):
        self._state_version += 1
        super().batch_repeat_interleave(repeats)
        for layer, state in self.swa_states.items():
            self.swa_states[layer] = HybridSwaState(*(
                tensor.repeat_interleave(repeats, dim=0) for tensor in state
            ))

    def batch_select_indices(self, indices):
        self._state_version += 1
        super().batch_select_indices(indices)
        for layer, state in self.swa_states.items():
            self.swa_states[layer] = HybridSwaState(*(
                tensor.index_select(0, indices.to(tensor.device)) for tensor in state
            ))


class _DecodeGraph:
    """Capture on the caller's cache so replay needs no per-token state copies."""

    @classmethod
    def prepare(cls, model, inputs, cache, graph=None, *, reuse_cache=False):
        if (
            inputs is None or not inputs.is_cuda or inputs.shape[1] != 1
            or model.training or torch.is_grad_enabled()
            or not isinstance(cache, Qwen35RWKVCache) or not cache.get_seq_length()
            or cache.batch_size != inputs.shape[0]
        ):
            return None
        if graph is not None and (
            graph.inputs.shape != inputs.shape or graph.inputs.device != inputs.device
            or graph.inputs.dtype != inputs.dtype or graph.version != graph.cache._state_version
        ):
            graph = None
        if graph is not None and graph.cache is cache:
            return graph

        handles = cache._inference_recurrent_states
        if any(handle.memory_layout["private_bytes_per_slot"] for handle in handles.values()):
            return None
        for index, (block, layer) in enumerate(zip(model.model.layers, cache.layers, strict=True)):
            # GDN selects its in-place conv and recurrent kernels only with a populated cache.
            if (
                layer.record_past or not layer.has_previous_state[0]
                or layer.conv_states[0] is None or layer._recurrent_states[0] is None
            ):
                return None
            if isinstance(block.tmix, RwkvAttention) and layer.dtype == torch.bfloat16:
                # Bucketed prefill can supply raw states before FlashRWKV2 creates its handles.
                if layer._recurrent_states[0].data_ptr() not in handles:
                    return None
            if isinstance(block.tmix, HybridSwaRwkvAttention):
                if index not in cache.swa_states:
                    return None
                rotary = block.tmix.rotary
                if rotary is not None and (
                    "dynamic" in rotary.rope_type or rotary.rope_type == "longrope"
                ):
                    return None
            if (
                isinstance(block.mlp, Qwen3_5MoeSparseMoeBlock)
                and block.mlp.experts.config._experts_implementation != "batched_mm"
            ):
                # Eager routing reads nonzero hits, and grouped_mm can copy offsets to the CPU.
                return None
        if graph is not None and reuse_cache:
            # Rollout caches are private. Native generate can return its cache to the caller.
            graph.restore(cache)
            return graph
        return cls(model, inputs, cache)

    def __init__(self, model, inputs, cache):
        self.inputs = inputs.clone(memory_format=torch.contiguous_format)
        self.cache = cache
        backup = cache.clone()

        def forward():
            self.logits = model(
                input_ids=self.inputs, cache=self.cache, use_cache=True, logits_to_keep=1,
                return_dict=True, _capturing_decode=True,
            ).logits

        device = inputs.device
        self.graph = _capture_graph(
            device, torch.cuda.Stream(device=device), None, forward, lambda: self.restore(backup),
        )
        self.version = cache._state_version

    def restore(self, cache):
        self.cache._seen_tokens = cache.get_seq_length()
        self.cache._stream_lengths.copy_(cache._stream_lengths)
        for source, target in zip(cache.layers, self.cache.layers, strict=True):
            # Access raw tensors to keep the captured FlashRWKV2 handles alive.
            for name in ("conv_states", "_recurrent_states"):
                for index, value in getattr(target, name).items():
                    if value is not None:
                        value.copy_(getattr(source, name)[index])
        for index, state in self.cache.swa_states.items():
            for target, source in zip(state, cache.swa_states[index], strict=True):
                target.copy_(source)

    def __call__(self, inputs):
        self.inputs.copy_(inputs)
        self.graph.replay()
        # advance()'s in-place GPU add replays, its Python bookkeeping does not.
        self.cache._seen_tokens += 1
        return self.logits


class Qwen35RWKVDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, rwkv_config, layer_idx, *, gqa_frontend=None):
        super().__init__()
        if isinstance(config, Qwen3_5MoeTextConfig):
            self.mlp = Qwen3_5MoeSparseMoeBlock(config)
            norm = Qwen3_5MoeRMSNorm
            gdn = Qwen3_5MoeGatedDeltaNet
        else:
            self.mlp = Qwen3_5MLP(config, config.intermediate_size)
            norm = Qwen3_5RMSNorm
            gdn = Qwen3_5GatedDeltaNet
        if rwkv_config is None:
            self.tmix = gdn(config, layer_idx)
        elif gqa_frontend and config.layer_types[layer_idx] == "full_attention":
            self.tmix = HybridSwaRwkvAttention(rwkv_config, layer_idx, **gqa_frontend)
        else:
            self.tmix = GaugeRwkvAttention(rwkv_config, layer_idx)
        self.input_layernorm = norm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = norm(config.hidden_size, eps=config.rms_norm_eps)

    def _mix_contiguous_spans(self, inputs, v_first, mask, position_ids=None):
        width = inputs.shape[1]
        positions = torch.arange(width, device=mask.device)
        starts = torch.where(mask, positions, width).amin(dim=1)
        ends = torch.where(mask, positions + 1, 0).amax(dim=1)
        spans = torch.stack((starts, ends, mask.sum(dim=1)), dim=1).tolist()
        if any(count and count != end - start for start, end, count in spans):
            return None
        if position_ids is not None:
            position_ids = position_ids.expand_as(mask)

        value_width = self.tmix.tmix_hidden_size if v_first is None else v_first.shape[-1]
        outputs, values = [], []
        for row, (start, end, count) in enumerate(spans):
            if not count:
                outputs.append(inputs.new_zeros(1, width, inputs.shape[-1]))
                values.append(inputs.new_zeros(1, width, value_width))
                continue
            active = (slice(row, row + 1), slice(start, end))
            first = None if v_first is None else v_first[active]
            kwargs = {} if position_ids is None else {"position_ids": position_ids[active]}
            output, first = rwkv_forward(self.tmix, inputs[active], first, cache=None, **kwargs)
            padding = (0, 0, start, width - end)
            outputs.append(F.pad(output, padding))
            values.append(F.pad(first, padding))
        return torch.cat(outputs, dim=0), torch.cat(values, dim=0)

    def forward(self, hidden, v_first=None, cache=None, mask=None, position_ids=None):
        inputs = self.input_layernorm(hidden)
        hybrid = isinstance(self.tmix, HybridSwaRwkvAttention)
        if not hybrid:
            position_ids = None
        if not isinstance(self.tmix, RwkvAttention):
            mixed = self.tmix(inputs, cache=cache, attention_mask=mask)
        elif mask is None:
            positions = {} if position_ids is None else {"position_ids": position_ids}
            mixed, v_first = rwkv_forward(self.tmix, inputs, v_first, cache=cache, **positions)
        elif cache is None and (
            contiguous := self._mix_contiguous_spans(inputs, v_first, mask, position_ids)
        ) is not None:
            mixed, v_first = contiguous
        elif hybrid:
            mixed, v_first = rwkv_forward(
                self.tmix, inputs, v_first, cache=cache, attention_mask=mask,
                position_ids=position_ids,
            )
        else:
            shift = state = None
            if cache is not None:
                shift, state, _ = cache.layer_states(
                    self.tmix.layer_idx, inputs, training=torch.is_grad_enabled()
                )
            outputs, values = [], []
            for index, active in enumerate(mask.unbind(1)):
                first = None if v_first is None else v_first[:, index : index + 1]
                output, first, next_shift, next_state = rwkv_reference(
                    self.tmix, inputs[:, index : index + 1], first, shift, state
                )
                shift = torch.where(active[:, None], next_shift, 0 if shift is None else shift)
                state = torch.where(
                    active[:, None, None, None], next_state, 0 if state is None else state
                )
                outputs.append(output * active[:, None, None])
                values.append(first)
            if cache is not None:
                cache.update_layer(
                    self.tmix.layer_idx, shift, state, training=torch.is_grad_enabled()
                )
            mixed, v_first = torch.cat(outputs, 1), torch.cat(values, 1)
        residual = (hidden.float() + mixed.float()).to(hidden.dtype)
        mlp_out = self.mlp(self.post_attention_layernorm(residual))
        return (residual.float() + mlp_out.float()).to(hidden.dtype), v_first


class _Qwen35RWKVPreTrainedModel(PreTrainedModel):
    config_class = Qwen35RWKVConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Qwen35RWKVDecoderLayer"]
    _keys_to_ignore_on_load_missing = [r"\.tmix\.r_scale$"]

    def _check_and_adjust_attn_implementation(self, attn_implementation, **kwargs):
        # The attention layers select their own kernels when SDPA is requested.
        if attn_implementation == "sdpa":
            attn_implementation = "eager"
        return super()._check_and_adjust_attn_implementation(attn_implementation, **kwargs)

    def _get_dtype_plan(self, dtype):
        buffers = {r"\.tmix\.(?:r_scale|rotary\.(?:original_)?inv_freq)$": torch.float32}
        compute_dtype = getattr(self.config, "mixed_precision_dtype", None)
        if compute_dtype is None:
            return super()._get_dtype_plan(dtype) | buffers
        compute_dtype = getattr(torch, compute_dtype)
        preserve_gdn = getattr(self.config, "preserve_native_gdn_precision", False)
        # Transformers resolves dtype=None to its default dtype before loading tensors.
        # Declare the checkpoint's mixed policy so the loader does not cast every weight alike.
        return {
            rf"^{escape(name)}$": _mixed_precision_dtype(
                name, compute_dtype, preserve_native_gdn_precision=preserve_gdn,
            )
            for name, _ in self.named_parameters(remove_duplicate=False)
        } | buffers

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, RwkvAttention):
            initialize_controls(module)
        elif isinstance(module, (Qwen3_5RMSNorm, Qwen3_5MoeRMSNorm)):
            module.weight.zero_()
        elif isinstance(module, (Qwen3_5GatedDeltaNet, Qwen3_5MoeGatedDeltaNet)):
            module.dt_bias.fill_(1)
            module.A_log.uniform_(0.01, 16).log_()
        elif isinstance(module, Qwen3_5MoeExperts):
            std = self.config.source_config.get("initializer_range", 0.02)
            module.gate_up_proj.normal_(0.0, std)
            module.down_proj.normal_(0.0, std)


class Qwen35RWKVModel(_Qwen35RWKVPreTrainedModel):
    gradient_checkpointing = False

    def __init__(self, config):
        super().__init__(config)
        source = config.get_source_config()
        frontend = config.gqa_frontend_kwargs()
        self.rwkv_config = config.get_rwkv_config()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(
            [
                Qwen35RWKVDecoderLayer(
                    source, config.get_rwkv_config(idx), idx, gqa_frontend=frontend,
                )
                for idx in range(config.num_hidden_layers)
            ]
        )
        norm = Qwen3_5MoeRMSNorm if config.variant == "moe" else Qwen3_5RMSNorm
        self.norm = norm(config.hidden_size, eps=source.rms_norm_eps)
        self.post_init()

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        inputs_embeds=None,
        position_ids=None,
        cache=None,
        use_cache=None,
        output_hidden_states=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Provide exactly one of input_ids or inputs_embeds")
        hidden = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        mask = None
        if attention_mask is not None:
            mask = attention_mask[:, -hidden.shape[1] :].bool()
            if hidden.shape[1] != 1 and mask.all():
                mask = None
        if use_cache is None:
            use_cache = cache is not None or (self.config.use_cache and not self.training)
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            cache = None
            use_cache = False
        if cache is None and use_cache:
            cache = Qwen35RWKVCache(self.config)
        if output_hidden_states is None:
            output_hidden_states = self.config.output_hidden_states
        intermediates = [] if output_hidden_states else None
        if position_ids is not None:
            position_ids = position_ids[..., -hidden.shape[1] :]
        first = None
        for layer in self.layers:
            if intermediates is not None:
                intermediates.append(hidden)
            layer_cache = (
                cache.for_layer(layer.tmix.layer_idx)
                if isinstance(cache, Qwen35RWKVCache)
                else cache
            )
            hidden, first = layer(
                hidden, first, cache=layer_cache, mask=mask, position_ids=position_ids,
            )
        if cache is not None:
            cache.advance(hidden.shape[1], hidden.shape[0], hidden.device)
        hidden = self.norm(hidden)
        if intermediates is not None:
            intermediates.append(hidden)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden,
            cache=cache if use_cache else None,
            hidden_states=None if intermediates is None else tuple(intermediates),
        )


class Qwen35RWKVForCausalLM(_Qwen35RWKVPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen35RWKVModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self._use_decode_cuda_graph = False
        self._decode_graph = None
        self.post_init()

    def enable_decode_cuda_graph(self, enabled=True):
        self._use_decode_cuda_graph = enabled
        if not enabled:
            self.clear_decode_graph()

    def clear_decode_graph(self):
        self._decode_graph = None

    def train(self, mode=True):
        if mode:
            self.enable_decode_cuda_graph(False)
        return super().train(mode)

    def _apply(self, fn, recurse=True):
        self.clear_decode_graph()
        return super()._apply(fn, recurse)

    @classmethod
    def _supports_default_dynamic_cache(cls):
        return False

    def prepare_inputs_for_generation(
        self, input_ids, next_sequence_length=None, cache=None, attention_mask=None,
        inputs_embeds=None, **kwargs,
    ):
        inputs = super().prepare_inputs_for_generation(
            input_ids, next_sequence_length=next_sequence_length, cache=cache,
            attention_mask=attention_mask, inputs_embeds=inputs_embeds, **kwargs,
        )
        tokens = inputs["input_ids"]
        if (
            cache is not None and cache.get_seq_length() > 0
            and tokens is not None and tokens.shape[1] == 1
        ):
            # Generated tokens are unmasked. Keep the full mask in generation's own kwargs.
            inputs["attention_mask"] = None
        return inputs

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        inputs_embeds=None,
        position_ids=None,
        cache=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        return_dict=None,
        **kwargs,
    ):
        return_dict = self.config.return_dict if return_dict is None else return_dict
        if self._use_decode_cuda_graph and not kwargs.pop("_capturing_decode", False):
            if (
                attention_mask is None and inputs_embeds is None and labels is None
                and use_cache is not False
                and isinstance(logits_to_keep, int) and logits_to_keep in (0, 1)
                and not (kwargs.get("output_hidden_states") or self.config.output_hidden_states)
                and not kwargs.get("output_attentions")
            ):
                self._decode_graph = _DecodeGraph.prepare(
                    self, input_ids, cache, self._decode_graph,
                )
                if self._decode_graph is not None:
                    # Direct callers may retain logits across subsequent replays.
                    result = CausalLMOutputWithPast(
                        logits=self._decode_graph(input_ids).clone(), cache=cache,
                    )
                    return result if return_dict else result.to_tuple()
            else:
                self.clear_decode_graph()
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            **kwargs,
        )
        keep = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        hidden = (
            outputs.last_hidden_state if labels is not None else outputs.last_hidden_state[:, keep]
        )
        logits = self.lm_head(hidden)
        loss = (
            None
            if labels is None
            else self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.vocab_size,
            )
        )
        result = CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
        )
        return result if return_dict else result.to_tuple()


def register_qwen35_rwkv():
    AutoConfig.register(Qwen35RWKVConfig.model_type, Qwen35RWKVConfig, exist_ok=True)
    AutoModelForCausalLM.register(Qwen35RWKVConfig, Qwen35RWKVForCausalLM, exist_ok=True)


register_qwen35_rwkv()
