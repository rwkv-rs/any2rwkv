"""Sparse attention to RWKV through a dense GQA intermediate."""

from ..utils.pipeline import ChainedSurgeon
from .gqa2rwkv import GQA2RWKVSurgeon
from .qsa2gqa import QSA2GQASurgeon


class QSA2RWKVSurgeon(ChainedSurgeon):
    def __init__(self, **kwargs):
        super().__init__(QSA2GQASurgeon(), GQA2RWKVSurgeon(**kwargs))
