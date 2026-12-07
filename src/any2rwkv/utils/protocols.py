"""Composable architecture surgery steps and their weight provenance."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field, replace
from typing import Any, Generic, TypeVar

import torch
import torch.distributed as dist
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

    def run_stages(self, state, source, stages: Iterable[dict], *, batch_iter=None, **kwargs):
        if isinstance(batch_iter, Iterator):
            batch_iter = tuple(batch_iter)
        for stage in stages:
            state = self.step2_intra_block_distill(state, source, batch_iter, **(kwargs | stage))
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
        block_loss_fn=None,
        block_steps=None,
        intra_config=None,
        block_config=None,
        val_iter=None,
        absorb_calibration=None,
        absorb_kwargs=None,
        metric_calibration=None,
        sharded=False,
        math_init=None,
        absorb_error=None,
        warn=True,
        strict=False,
    ) -> tuple[TTarget, SurgeryResult]:
        if mode not in {"audit", "init_only", "full"}:
            raise ValueError(f"unknown surgery mode {mode!r}")
        spec = self.step0_load_architecture(source)
        if mode == "audit":
            report = self.step5_collect_metrics(source, None, calibration)
            return spec.target, SurgeryResult(reports=[report])
        shard_options = {"sharded": True} if sharded else {}
        state = (math_init or self.step1_math_init)(source, spec, calibration)
        result = SurgeryResult()
        result.progress["math_init"] = self.check_progress(state, spec, warn=False)
        if mode == "full":
            batches = calibration if batch_iter is None else batch_iter
            if stages is None:
                stages = ({},)
            state = self.run_stages(
                state, source, stages, batch_iter=batches, config=intra_config, val_iter=val_iter,
                **shard_options,
            )
            result.progress["intra_block_distill"] = self.check_progress(state, spec, warn=False)
        state = (absorb_error or self.step3_absorb_error)(
            state,
            source,
            calibration if absorb_calibration is None else absorb_calibration,
            **(absorb_kwargs or {}),
        )
        result.progress["absorb_error"] = self.check_progress(state, spec, warn=False)
        if mode == "full":
            state = self.step4_blockwise_distill(
                state,
                source if source_block is None else source_block,
                target_block,
                cache,
                forward=block_forward,
                loss_fn=block_loss_fn,
                steps=block_steps,
                config=block_config,
                **shard_options,
            )
        state.stage = "final"
        result.progress["final"] = self.check_progress(state, spec, warn=warn, strict=strict)
        result.reports = [
            *state.reports,
            self.step5_collect_metrics(
                source,
                state.module,
                calibration if metric_calibration is None else metric_calibration,
                **shard_options,
            ),
        ]
        result.assigned_keys = state.assigned_keys.copy()
        return state.module, result


@dataclass(frozen=True)
class DistillConfig:
    epochs: int = 1
    batch_size: int = 2
    lr: float = 1e-3
    decay_lr_scale: float = 0.02
    warmup_ratio: float = 0.1
    grad_clip: float = 1.0
    val_fraction: float = 0.1
    patience: int | None = None
    min_delta: float = 1e-5
    projection_lr_scale: float = 0.1
    full_rate_decay: tuple[str, ...] = ()


@dataclass(frozen=True)
class DistillSummary:
    train_nmse: float
    val_nmse: float | None
    best_epoch: int
    steps: int


def distill_parameter_groups(
    named_parameters, lr, decay_lr_scale, *, projection_lr_scale=1.0, full_rate_decay=(),
):
    groups = {
        scale: {"params": [], "lr": lr * scale}
        for scale in (1.0, decay_lr_scale, projection_lr_scale)
    }
    projections = {"r_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight"}
    for name, parameter in named_parameters:
        leaf = name.rsplit(".", 1)[-1]
        scale = 1.0
        free_decay = name in full_rate_decay or leaf in full_rate_decay
        if leaf in {"w0", "w1", "w2"} and not free_decay:
            scale = decay_lr_scale
        elif ".".join(name.rsplit(".", 2)[-2:]) in projections:
            scale = projection_lr_scale
        groups[scale]["params"].append(parameter)
    return [group for group in groups.values() if group["params"]]


def distill_lr_schedule(optimizer, total, warmup_ratio):
    warmup = min(total - 1, math.ceil(warmup_ratio * total))

    def lr_factor(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(total - warmup, 1)
        return (1 + math.cos(math.pi * progress)) / 2

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)


def _slice_pair(inputs, teacher, part):
    if isinstance(inputs, tuple):
        return tuple(tensor[part] if tensor is not None else None for tensor in inputs), teacher[
            part
        ]
    return inputs[part], teacher[part]


def _batch_pairs(pairs, batch_size):
    for inputs, teacher in pairs:
        if inputs is None:
            yield inputs, teacher
            continue
        for start in range(0, teacher.shape[0], batch_size):
            yield _slice_pair(inputs, teacher, slice(start, start + batch_size))


def fit_outputs(
    module: nn.Module,
    pairs: Iterable,
    forward: Callable,
    *,
    steps=None,
    lr=None,
    config: DistillConfig | None = None,
    val_pairs=None,
    accept=None,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    sharded: bool = False,
) -> DistillSummary:
    """Fit replicated parameters and restore the best held-out weights.

    Under distributed execution, ``sharded`` means the caller partitioned the data.
    Supply an explicit ``val_pairs`` iterable (possibly empty) to use a global holdout.
    """
    legacy = config is None and steps is not None
    config = config or DistillConfig(val_fraction=0.0 if legacy else 0.1)
    if lr is not None:
        config = replace(config, lr=lr)
    if config.batch_size < 1 or not 0 <= config.val_fraction < 1:
        raise ValueError("distillation requires a positive batch size and val_fraction in [0, 1)")
    if config.epochs < 0 or (steps is not None and steps < 0) or not 0 <= config.warmup_ratio <= 1:
        raise ValueError(
            "distillation requires nonnegative epochs/steps and warmup_ratio in [0, 1]"
        )
    pairs = tuple(pairs)
    if steps == 0 or config.epochs == 0:
        return DistillSummary(train_nmse=0.0, val_nmse=None, best_epoch=0, steps=0)
    if not legacy:
        if val_pairs is None and config.val_fraction and all(x is not None for x, _ in pairs):
            count = sum(len(teacher) for _, teacher in pairs)
            split = count - max(1, int(count * config.val_fraction))
            if split > 0:
                training, val_pairs = [], []
                for inputs, teacher in pairs:
                    if split >= len(teacher):
                        training.append((inputs, teacher))
                    elif split <= 0:
                        val_pairs.append((inputs, teacher))
                    else:
                        training.append(_slice_pair(inputs, teacher, slice(None, split)))
                        val_pairs.append(_slice_pair(inputs, teacher, slice(split, None)))
                    split -= len(teacher)
                pairs = training
        pairs = tuple(_batch_pairs(pairs, config.batch_size))
    validation = tuple(_batch_pairs(val_pairs or (), config.batch_size))
    named = [(name, param) for name, param in module.named_parameters() if param.requires_grad]
    parameters = [param for _, param in named]
    distributed = dist.is_initialized() and dist.get_world_size() > 1
    batches_per_epoch = len(pairs)
    held_out = bool(validation)
    if distributed:
        rank, world_size = dist.get_rank(), dist.get_world_size()
        if not sharded:
            pairs, validation = pairs[rank::world_size], validation[rank::world_size]
        counts = torch.tensor([len(pairs), len(validation)], device=parameters[0].device)
        dist.all_reduce(counts, op=dist.ReduceOp.MAX)
        batches_per_epoch, validation_count = counts.tolist()
        held_out = validation_count > 0
    if not batches_per_epoch:
        return DistillSummary(train_nmse=0.0, val_nmse=None, best_epoch=0, steps=0)

    # Pad the epoch with gradient-free steps so empty shards also enter every collective.
    training = pairs + (None,) * (batches_per_epoch - len(pairs))
    device = parameters[0].device
    # Keep sub-BF16 updates and optimizer statistics in FP32.
    masters = [
        nn.Parameter(param.detach().float())
        if param.dtype in (torch.bfloat16, torch.float16)
        else param
        for param in parameters
    ]
    groups = distill_parameter_groups(
        ((name, master) for (name, _), master in zip(named, masters, strict=True)),
        config.lr,
        config.decay_lr_scale,
        projection_lr_scale=config.projection_lr_scale,
        full_rate_decay=config.full_rate_decay,
    )
    optimizer = torch.optim.AdamW(groups, fused=False)
    total = steps if steps is not None else config.epochs * batches_per_epoch
    scheduler = distill_lr_schedule(optimizer, total, config.warmup_ratio)

    def errors(inputs, teacher):
        prediction = forward(inputs).float()
        teacher = teacher.float()
        return F.mse_loss(prediction, teacher, reduction="sum"), teacher.square().sum()

    @torch.no_grad()
    def evaluate(batches):
        totals = torch.zeros(2, device=device, dtype=torch.float64)
        for inputs, teacher in batches:
            if loss_fn is None:
                prediction, target = forward(inputs).float(), teacher.float()
                totals[0] += (prediction - target).square().sum(dtype=torch.float64)
                totals[1] += target.square().sum(dtype=torch.float64)
            else:
                tokens = teacher.numel() // teacher.shape[-1] if teacher.ndim >= 2 else 1
                totals[0] += loss_fn(forward(inputs), teacher).double() * tokens
                totals[1] += tokens
        if distributed:
            dist.all_reduce(totals)
        error, energy = totals.tolist()
        score = error / max(energy, 1e-8)
        if not math.isfinite(score):
            raise FloatingPointError("non-finite distillation validation loss")
        return score

    def accepted():
        if not distributed:
            return accept(module)
        result = [bool(accept(module)) if rank == 0 else None]
        dist.broadcast_object_list(result, src=0, device=device)
        return result[0]

    best_epoch = stale = completed = 0
    track_best = held_out or accept is not None
    scoring = validation if held_out else pairs
    best = [parameter.detach().clone() for parameter in parameters] if track_best else []
    best_score = evaluate(scoring) if track_best else None
    significant_score = best_score
    try:
        with torch.enable_grad():
            for step in range(total):
                pair = training[step % batches_per_epoch]
                optimizer.zero_grad(set_to_none=True)
                gradients = (None,) * len(parameters)
                invalid = torch.zeros((), device=device, dtype=torch.bool)
                if pair is not None:
                    inputs, teacher = pair
                    if loss_fn is None:
                        error, energy = errors(inputs, teacher)
                        loss = error / energy.clamp_min(1e-8)
                    else:
                        loss = loss_fn(forward(inputs), teacher)
                    invalid = ~torch.isfinite(loss)
                    if loss.requires_grad:
                        gradients = torch.autograd.grad(loss, parameters, allow_unused=True)
                if distributed:
                    active = torch.tensor(
                        [gradient is not None for gradient in gradients],
                        device=device, dtype=torch.float32,
                    )
                    flat = torch.cat([active, invalid.float().reshape(1), *[
                        torch.zeros(master.numel(), device=device) if gradient is None
                        else gradient.float().reshape(-1)
                        for master, gradient in zip(masters, gradients, strict=True)
                    ]])
                    dist.all_reduce(flat)
                    flat.div_(world_size)
                    indicators = flat[:len(masters) + 1].tolist()
                    gradients = [
                        part.view_as(master) if used else None
                        for used, master, part in zip(
                            indicators[:-1], masters,
                            flat[len(masters) + 1:].split([p.numel() for p in masters]),
                            strict=True,
                        )
                    ]
                    invalid = indicators[-1]
                if invalid:
                    raise FloatingPointError("non-finite distillation loss")
                for master, gradient in zip(masters, gradients, strict=True):
                    master.grad = None if gradient is None else gradient.detach().to(master.dtype)
                nn.utils.clip_grad_norm_(masters, config.grad_clip, error_if_nonfinite=True)
                optimizer.step()
                with torch.no_grad():
                    for parameter, master in zip(parameters, masters, strict=True):
                        if parameter is not master:
                            parameter.copy_(master)
                scheduler.step()
                completed += 1
                if track_best and (completed % batches_per_epoch == 0 or completed == total):
                    epoch = math.ceil(completed / batches_per_epoch)
                    score = evaluate(scoring)
                    if score < best_score:
                        with torch.no_grad():
                            candidate = [parameter.detach().clone() for parameter in parameters]
                            if accept is None or accepted():
                                best_score, best_epoch, best = score, epoch, candidate
                            else:
                                # Shorten a candidate update that crosses the acceptance boundary.
                                for fraction in (0.5, 0.25, 0.125):
                                    for parameter, base, proposed in zip(
                                        parameters, best, candidate, strict=True
                                    ):
                                        parameter.copy_(base.lerp(proposed, fraction))
                                    if accepted() and (trial := evaluate(scoring)) < best_score:
                                        best_score, best_epoch = trial, epoch
                                        best = [p.detach().clone() for p in parameters]
                                        break
                                for parameter, proposed in zip(parameters, candidate, strict=True):
                                    parameter.copy_(proposed)
                    if best_score < significant_score - config.min_delta:
                        significant_score, stale = best_score, 0
                    else:
                        stale += 1
                    if config.patience is not None and stale > 0 and stale >= config.patience:
                        break
    finally:
        with torch.no_grad():
            for parameter, snapshot in zip(parameters, best):
                parameter.copy_(snapshot)
    return DistillSummary(evaluate(pairs), best_score if held_out else None, best_epoch, completed)
