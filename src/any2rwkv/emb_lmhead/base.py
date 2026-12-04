"""Embedding and language model head surgery interface."""

from ..utils.protocols import BlockSurgeon, TIntermediate, TSource, TTarget


class EmbLMHeadSurgeon(BlockSurgeon[TSource, TTarget, TIntermediate]):
    """Surgery on the vocabulary-facing parameters."""
