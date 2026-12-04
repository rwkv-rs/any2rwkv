"""Shared contracts, orchestration and measurements."""

from .contract import SurgeryIncompleteWarning, TensorSpec, WeightContract, WeightProgressReport
from .metrics import ErrorReport, cosine_similarity, max_abs_error, nmse, relative_l2_error
from .pipeline import ChainedSurgeon
from .protocols import ArchitectureSpec, BlockSurgeon, SurgeryResult, SurgeryState

__all__ = [
    "ArchitectureSpec",
    "BlockSurgeon",
    "ChainedSurgeon",
    "ErrorReport",
    "SurgeryIncompleteWarning",
    "SurgeryResult",
    "SurgeryState",
    "TensorSpec",
    "WeightContract",
    "WeightProgressReport",
    "cosine_similarity",
    "max_abs_error",
    "nmse",
    "relative_l2_error",
]
