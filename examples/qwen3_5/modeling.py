"""Qwen3.5 text decoder with canonical RWKV-7 TimeMix."""

from copy import copy

import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedConfig, PreTrainedModel
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5MLP, Qwen3_5RMSNorm
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeRMSNorm,
    Qwen3_5MoeSparseMoeBlock,
)
from transformers.models.rwkv.configuration_rwkv import RwkvConfig
from transformers.models.rwkv.modeling_rwkv import RwkvAttention, RwkvCache
from transformers.utils.deprecation import deprecate_kwarg

from any2rwkv.tmix.base import (
    GaugeRwkvAttention,
    initialize_controls,
    rwkv_forward,
    rwkv_reference,
)

from .presets import detect_variant


class Qwen35RWKVConfig(PreTrainedConfig):
    model_type = "qwen3_5_rwkv"

    def __init__(
        self, source_config=None, rwkv_config=None, variant=None, rwkv_layer_configs=None, **kwargs
    ):
        super().__init__(**kwargs)
        if source_config is None:
            source_config = Qwen3_5TextConfig()
        if not isinstance(source_config, dict):
            source_config = source_config.to_dict()
        source_config = source_config.get("text_config", source_config)
        self.source_config = source_config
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
        shared_config = rwkv_config is not None
        if rwkv_layer_configs is not None:
            if len(rwkv_layer_configs) != self.num_hidden_layers:
                raise ValueError("Provide one RWKV config per decoder layer")
            if rwkv_config is None:
                rwkv_config = rwkv_layer_configs[0]
        if rwkv_config is None:
            rwkv_config = RwkvConfig(
                vocab_size=self.vocab_size,
                hidden_size=self.hidden_size,
                num_hidden_layers=self.num_hidden_layers,
                tmix_hidden_size=geometry.tmix_hidden_size,
                head_size=128,
                decay_scale=8.0,
                gate_low_rank_dim=geometry.tmix_hidden_size,
                decay_low_rank_dim=geometry.gdn_value_heads * 8,
                a_low_rank_dim=geometry.gdn_value_heads * 2,
            )
        self.rwkv_config = rwkv_config if isinstance(rwkv_config, dict) else rwkv_config.to_dict()
        if rwkv_layer_configs is None and not shared_config:
            rwkv_layer_configs = [
                self.rwkv_config
                | {
                    "head_size": 128 if kind == "linear_attention" else source_config["head_dim"],
                    "gate_low_rank_dim": geometry.tmix_hidden_size
                    * (2 if kind == "linear_attention" else 1),
                }
                for kind in source_config["layer_types"]
            ]
        if rwkv_layer_configs is not None:
            rwkv_layer_configs = [
                (RwkvConfig.from_dict(cfg) if isinstance(cfg, dict) else cfg).to_dict()
                for cfg in rwkv_layer_configs
            ]
            if any(
                cfg["tmix_hidden_size"] != self.rwkv_config["tmix_hidden_size"]
                for cfg in rwkv_layer_configs
            ):
                raise ValueError("RWKV layers must share a TimeMix width for the value residual")
        self.rwkv_layer_configs = rwkv_layer_configs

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
        return RwkvConfig.from_dict(config)


class Qwen35RWKVCache(RwkvCache):
    """Provide the pinned cache operations with each layer's configuration."""

    def __init__(self, config):
        shared = config.get_rwkv_config()
        shared.num_hidden_layers = config.num_hidden_layers
        super().__init__(shared)
        views = []
        for index in range(config.num_hidden_layers):
            # All views share the layer tensors, recurrent handles and kernel metadata.
            view = copy(self)
            view.config = config.get_rwkv_config(index)
            view._layer_views = None
            views.append(view)
        self._layer_views = views
        # The inherited clone and detach methods reconstruct the cache with self.config.
        self.config = config

    def for_layer(self, layer_idx):
        return self if self._layer_views is None else self._layer_views[layer_idx]

    def layer_states(self, layer_idx, hidden_states, **kwargs):
        return RwkvCache.layer_states(self.for_layer(layer_idx), layer_idx, hidden_states, **kwargs)


class Qwen35RWKVDecoderLayer(nn.Module):
    def __init__(self, config, rwkv_config, layer_idx):
        super().__init__()
        self.tmix = GaugeRwkvAttention(rwkv_config, layer_idx)
        if isinstance(config, Qwen3_5MoeTextConfig):
            self.mlp = Qwen3_5MoeSparseMoeBlock(config)
            norm = Qwen3_5MoeRMSNorm
        else:
            self.mlp = Qwen3_5MLP(config, config.intermediate_size)
            norm = Qwen3_5RMSNorm
        self.input_layernorm = norm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = norm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden, v_first=None, cache=None, mask=None):
        inputs = self.input_layernorm(hidden)
        if mask is None:
            mixed, v_first = rwkv_forward(self.tmix, inputs, v_first, cache=cache)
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
        residual = hidden + mixed
        return residual + self.mlp(self.post_attention_layernorm(residual)), v_first


class _Qwen35RWKVPreTrainedModel(PreTrainedModel):
    config_class = Qwen35RWKVConfig
    base_model_prefix = "model"
    _no_split_modules = ["Qwen35RWKVDecoderLayer"]
    _keys_to_ignore_on_load_missing = [r"\.tmix\.r_scale$"]

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, RwkvAttention):
            initialize_controls(module)
        elif isinstance(module, (Qwen3_5RMSNorm, Qwen3_5MoeRMSNorm)):
            module.weight.zero_()


class Qwen35RWKVModel(_Qwen35RWKVPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        source = config.get_source_config()
        self.rwkv_config = config.get_rwkv_config()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(
            [
                Qwen35RWKVDecoderLayer(source, config.get_rwkv_config(idx), idx)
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
            if mask.all():
                mask = None
        if use_cache is None:
            use_cache = cache is not None or (self.config.use_cache and not self.training)
        if cache is None and use_cache:
            cache = Qwen35RWKVCache(self.config)
        if output_hidden_states is None:
            output_hidden_states = self.config.output_hidden_states
        intermediates = [] if output_hidden_states else None
        first = None
        for layer in self.layers:
            if intermediates is not None:
                intermediates.append(hidden)
            layer_cache = (
                cache.for_layer(layer.tmix.layer_idx)
                if isinstance(cache, Qwen35RWKVCache)
                else cache
            )
            hidden, first = layer(hidden, first, layer_cache, mask)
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
        self.post_init()

    @classmethod
    def _supports_default_dynamic_cache(cls):
        return False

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
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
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
        return_dict = self.config.return_dict if return_dict is None else return_dict
        return result if return_dict else result.to_tuple()


AutoConfig.register(Qwen35RWKVConfig.model_type, Qwen35RWKVConfig)
AutoModelForCausalLM.register(Qwen35RWKVConfig, Qwen35RWKVForCausalLM)
