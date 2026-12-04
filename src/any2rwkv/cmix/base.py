"""Channel-mixing surgery interface."""

from ..utils.protocols import BlockSurgeon, TIntermediate, TSource, TTarget


class CmixSurgeon(BlockSurgeon[TSource, TTarget, TIntermediate]):
    """Surgery on the token-local feed-forward block."""
