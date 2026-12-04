"""Hyper-connection surgery interface."""

from ..utils.protocols import BlockSurgeon, TIntermediate, TSource, TTarget


class HyperConnectionSurgeon(BlockSurgeon[TSource, TTarget, TIntermediate]):
    """Surgery on residual streams."""
