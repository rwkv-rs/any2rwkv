"""Embedding and language model head surgeries."""

from .base import EmbLMHeadSurgeon
from .vocab_transplant import VocabTransplantSurgeon

__all__ = ["EmbLMHeadSurgeon", "VocabTransplantSurgeon"]
