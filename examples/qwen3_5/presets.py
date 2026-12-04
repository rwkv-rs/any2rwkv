"""Geometry of the supported Qwen3.5 text checkpoints."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Qwen35Variant:
    name: str
    kind: str
    hidden_size: int
    tmix_hidden_size: int
    num_hidden_layers: int
    gdn_key_heads: int
    gdn_value_heads: int
    gqa_query_heads: int
    gqa_kv_heads: int
    num_experts: int = 0
    experts_per_token: int = 0
    shared_expert: bool = False


PRESETS = {
    variant.name: variant
    for variant in (
        Qwen35Variant("qwen3_5-2b", "dense", 2048, 2048, 24, 16, 16, 8, 2),
        Qwen35Variant("qwen3_5-27b", "dense", 5120, 6144, 64, 16, 48, 24, 4),
        Qwen35Variant("qwen3_5-35b-a3b", "moe", 2048, 4096, 40, 16, 32, 16, 2, 256, 8, True),
    )
}


def detect_variant(config):
    """Read the geometry from either a nested HF config or its text config."""
    if not isinstance(config, dict):
        config = config.to_dict()
    config = config.get("text_config", config)
    experts = config.get("num_experts", 0)
    geometry = Qwen35Variant(
        "custom",
        "moe" if experts else "dense",
        config["hidden_size"],
        config["linear_num_value_heads"] * config["linear_value_head_dim"],
        config["num_hidden_layers"],
        config["linear_num_key_heads"],
        config["linear_num_value_heads"],
        config["num_attention_heads"],
        config["num_key_value_heads"],
        experts,
        config.get("num_experts_per_tok", 0),
        bool(config.get("shared_expert_intermediate_size", 0)),
    )
    for variant in PRESETS.values():
        if geometry == Qwen35Variant(
            "custom", **{key: value for key, value in vars(variant).items() if key != "name"}
        ):
            return variant
    return geometry
