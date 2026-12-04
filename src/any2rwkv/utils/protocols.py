"""Composable architecture surgery steps and their weight provenance."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

import torch
import torch.nn.functional as F
from torch import nn

from .contract import WeightContract, WeightProgressReport
from .metrics import ErrorReport

TSource = TypeVar("TSource", bound=nn.Module)
TTarget = TypeVar("TTarget", bound=nn.Module)
TIntermediate = TypeVar("TIntermediate", bound=nn.Module)
TModule = TypeVar("TModule", bound=nn.Module)


@dataclass
class ArchitectureSpec(Generic[TSource, TTarget]):
    source_type: type[TSource]
    target: TTarget
    source_config: Any = None
    target_config: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)
    target_contract: WeightContract = field(init=False)

    def __post_init__(self):
        self.target_contract = WeightContract.from_module(self.target)

    @property
    def target_type(self) -> type[TTarget]:
        return type(self.target)


@dataclass
class SurgeryState(Generic[TModule]):
    module: TModule
    assigned_keys: set[str] = field(default_factory=set)
    stage: str = "math_init"
    reports: list[ErrorReport] = field(default_factory=list)


@dataclass
class SurgeryResult:
    progress: dict[str, WeightProgressReport] = field(default_factory=dict)
    reports: list[ErrorReport] = field(default_factory=list)
    hops: list[SurgeryResult] = field(default_factory=list)
    assigned_keys: set[str] = field(default_factory=set)


class BlockSurgeon(ABC, Generic[TSource, TTarget, TIntermediate]):
    @abstractmethod
    def step0_load_architecture(self, source: TSource) -> ArchitectureSpec[TSource, TTarget]:
        """Construct the target and its weight contract."""

    @abstractmethod
    def step1_math_init(
        self, source: TSource, spec: ArchitectureSpec[TSource, TTarget], calibration=None
    ) -> SurgeryState[TIntermediate]:
        """Assign mathematical initialization weights."""

    def step2_intra_block_distill(self, state, source, batch_iter=None, **kwargs):
        return state

    def step3_absorb_error(self, state, source, calibration=None, **kwargs):
        return state

    def step4_blockwise_distill(self, state, source_block, target_block=None, cache=None, **kwargs):
        return state

    def step5_collect_metrics(self, source, candidate, calibration=None, **kwargs):
        return ErrorReport("final")

    def check_progress(self, state, spec, *, warn=True, strict=False):
        module = state.module
        scaffold = getattr(module, "canonical", module)
        extras = (
            set(module.state_dict()) - {f"canonical.{key}" for key in scaffold.state_dict()}
            if scaffold is not module
            else ()
        )
        report = spec.target_contract.check(
            scaffold, state.assigned_keys, scaffold_remaining=extras
        )
        if strict:
            report.assert_complete(state.stage)
        elif warn:
            report.warn_if_incomplete(state.stage)
        return report

    def run_stages(self, state, source, stages: Iterable[dict], *, batch_iter=None):
        if isinstance(batch_iter, Iterator):
            batch_iter = tuple(batch_iter)
        for stage in stages:
            state = self.step2_intra_block_distill(state, source, batch_iter, **stage)
        return state

    def run(
        self,
        source: TSource,
        calibration=None,
        *,
        mode="full",
        stages=None,
        batch_iter=None,
        cache=None,
        source_block=None,
        target_block=None,
        block_forward=None,
        block_steps=0,
        warn=True,
        strict=False,
    ) -> tuple[TTarget, SurgeryResult]:
        if mode not in {"audit", "init_only", "full"}:
            raise ValueError(f"unknown surgery mode {mode!r}")
        spec = self.step0_load_architecture(source)
        if mode == "audit":
            report = self.step5_collect_metrics(source, None, calibration)
            return spec.target, SurgeryResult(reports=[report])
        state = self.step1_math_init(source, spec, calibration)
        result = SurgeryResult()
        result.progress["math_init"] = self.check_progress(state, spec, warn=False)
        if mode == "full":
            batches = calibration if batch_iter is None else batch_iter
            state = (
                self.step2_intra_block_distill(state, source, batches)
                if stages is None
                else self.run_stages(state, source, stages, batch_iter=batches)
            )
            result.progress["intra_block_distill"] = self.check_progress(state, spec, warn=False)
        state = self.step3_absorb_error(state, source, calibration)
        result.progress["absorb_error"] = self.check_progress(state, spec, warn=False)
        if mode == "full":
            state = self.step4_blockwise_distill(
                state,
                source if source_block is None else source_block,
                target_block,
                cache,
                forward=block_forward,
                steps=block_steps,
            )
        state.stage = "final"
        result.progress["final"] = self.check_progress(state, spec, warn=warn, strict=strict)
        result.reports = [
            *state.reports,
            self.step5_collect_metrics(source, state.module, calibration),
        ]
        result.assigned_keys = state.assigned_keys.copy()
        return state.module, result


def fit_outputs(module: nn.Module, pairs: Iterable, forward: Callable, *, steps, lr=1e-3):
    """Fit a module to fixed teacher outputs with normalized squared error."""
    pairs = tuple(pairs)
    if not pairs or not steps:
        return
    parameters = [parameter for parameter in module.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=lr, fused=False)
    with torch.enable_grad():
        for step in range(steps):
            inputs, teacher = pairs[step % len(pairs)]
            optimizer.zero_grad(set_to_none=True)
            prediction = forward(inputs)
            loss = F.mse_loss(prediction.float(), teacher.float())
            loss = loss / teacher.float().square().mean().clamp_min(1e-8)
            gradients = torch.autograd.grad(loss, parameters, allow_unused=True)
            for parameter, gradient in zip(parameters, gradients, strict=True):
                parameter.grad = gradient
            optimizer.step()
