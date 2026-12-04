"""End-to-end Qwen3.5 text architecture surgery."""

from .modeling import Qwen35RWKVConfig, Qwen35RWKVForCausalLM
from .presets import PRESETS, Qwen35Variant, detect_variant

__all__ = [
    "PRESETS",
    "Qwen35RWKVConfig",
    "Qwen35RWKVForCausalLM",
    "Qwen35Variant",
    "detect_variant",
]
