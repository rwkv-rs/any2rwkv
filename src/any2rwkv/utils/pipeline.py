"""Compose two surgeries through a trained intermediate architecture."""

from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from torch import nn

from .protocols import ArchitectureSpec, BlockSurgeon, SurgeryResult, SurgeryState, TSource, TTarget

TMid = TypeVar("TMid", bound=nn.Module)


@dataclass
class _ChainedState(SurgeryState):
    intermediate: nn.Module | None = None


class ChainedSurgeon(BlockSurgeon[TSource, TTarget, Any], Generic[TSource, TMid, TTarget]):
    def __init__(
        self, first: BlockSurgeon[TSource, TMid, Any], second: BlockSurgeon[TMid, TTarget, Any]
    ):
        self.first = first
        self.second = second

    def step0_load_architecture(self, source):
        first_spec = self.first.step0_load_architecture(source)
        second_spec = self.second.step0_load_architecture(first_spec.target)
        return ArchitectureSpec(
            type(source),
            second_spec.target,
            first_spec.source_config,
            second_spec.target_config,
            {"first": first_spec, "second": second_spec},
        )

    def step1_math_init(self, source, spec, calibration=None):
        first = self.first.step1_math_init(source, spec.metadata["first"], calibration)
        first = self.first.step3_absorb_error(first, source, calibration)
        second = self.second.step1_math_init(first.module, spec.metadata["second"], calibration)
        return _ChainedState(
            second.module,
            second.assigned_keys,
            second.stage,
            first.reports + second.reports,
            first.module,
        )

    @staticmethod
    def _carry(state, transitioned):
        return _ChainedState(
            transitioned.module,
            transitioned.assigned_keys,
            transitioned.stage,
            transitioned.reports,
            state.intermediate,
        )

    def step2_intra_block_distill(self, state, source, batch_iter=None, **kwargs):
        return self._carry(
            state,
            self.second.step2_intra_block_distill(state, state.intermediate, batch_iter, **kwargs),
        )

    def step3_absorb_error(self, state, source, calibration=None, **kwargs):
        return self._carry(
            state, self.second.step3_absorb_error(state, state.intermediate, calibration, **kwargs)
        )

    def step4_blockwise_distill(self, state, source_block, target_block=None, cache=None, **kwargs):
        return self._carry(
            state,
            self.second.step4_blockwise_distill(state, source_block, target_block, cache, **kwargs),
        )

    def step5_collect_metrics(self, source, candidate, calibration=None, **kwargs):
        intermediate, _ = self.first.run(source, calibration, mode="init_only", warn=False)
        return self.second.step5_collect_metrics(intermediate, candidate, calibration, **kwargs)

    def run(self, source, calibration=None, *, intermediate_options=None, **kwargs):
        options = {"mode": kwargs.get("mode", "full"), **(intermediate_options or {})}
        intermediate, first = self.first.run(source, calibration, **options)
        target, second = self.second.run(intermediate, calibration, **kwargs)
        return target, SurgeryResult(
            second.progress, first.reports + second.reports, [first, second], second.assigned_keys
        )
