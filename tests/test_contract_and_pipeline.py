import ast
from dataclasses import asdict
from datetime import timedelta
from importlib.util import resolve_name
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch import nn

from any2rwkv.utils import (
    ArchitectureSpec,
    BlockSurgeon,
    ChainedSurgeon,
    ErrorReport,
    SurgeryIncompleteWarning,
    SurgeryState,
    WeightContract,
)
from any2rwkv.utils.cache import LastLayerCache
from any2rwkv.utils.protocols import DistillConfig, fit_outputs


def test_contract_distinguishes_missing_assigned_nonfinite_and_scaffold():
    target = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
    candidate = nn.Sequential(nn.Linear(2, 3), nn.Linear(2, 2, bias=False), nn.Linear(2, 2))
    candidate[1].weight.data[0, 0] = torch.nan
    contract = WeightContract.from_module(target)
    report = contract.check(candidate, {"0.weight", "1.weight"})
    assert report.shape_mismatch["0.weight"] == ((2, 2), (3, 2))
    assert report.uninitialized == ["1.weight"]
    assert report.missing == ["1.bias"]
    assert report.scaffold_remaining == ["2.bias", "2.weight"]
    assert report.completion_ratio == 0
    with pytest.warns(SurgeryIncompleteWarning, match="1.bias"):
        report.warn_if_incomplete("math")
    with pytest.raises(RuntimeError, match="math"):
        report.assert_complete("math")
    assert contract.check(target, set(target.state_dict())).is_complete
    assert contract.check(target, set()).uninitialized == list(target.state_dict())


class AffineSurgeon(BlockSurgeon):
    def __init__(self, scale):
        self.scale = scale
        self.steps = []

    def step0_load_architecture(self, source):
        self.steps.append(0)
        return ArchitectureSpec(type(source), nn.Linear(2, 2, bias=False))

    def step1_math_init(self, source, spec, calibration=None):
        self.steps.append(1)
        with torch.no_grad():
            spec.target.weight.copy_(source.weight * self.scale)
        return SurgeryState(spec.target, {"weight"})

    def step2_intra_block_distill(self, state, source, batch_iter=None, **kwargs):
        self.steps.append(2)
        return state

    def step3_absorb_error(self, state, source, calibration=None, **kwargs):
        self.steps.append(3)
        return state

    def step4_blockwise_distill(self, state, source_block, target_block=None, cache=None, **kwargs):
        self.steps.append(4)
        return state

    def step5_collect_metrics(self, source, candidate, calibration=None, **kwargs):
        self.steps.append(5)
        return ErrorReport("final", {"scale": self.scale})


def test_chain_preserves_both_hops_and_stage_order():
    source = nn.Linear(2, 2, bias=False)
    first, second = AffineSurgeon(2), AffineSurgeon(3)
    target, result = ChainedSurgeon(first, second).run(source, strict=True, stages=[{}, {}])
    torch.testing.assert_close(target.weight, 6 * source.weight)
    assert first.steps == [0, 1, 2, 3, 4, 5]
    assert second.steps == [0, 1, 2, 2, 3, 4, 5]
    assert [report.metrics["scale"] for report in result.reports] == [2, 3]
    assert all(hop.progress["final"].is_complete for hop in result.hops)


def test_cache_advances_hidden_and_first_value_together(tmp_path):
    cache = LastLayerCache(tmp_path)
    hidden = torch.randn(2, 3, 5)
    first = torch.randn(2, 3, 8).bfloat16()
    cache.store(hidden, v_first=first)
    cache.advance()
    torch.testing.assert_close(cache.load(), hidden)
    torch.testing.assert_close(cache.load_v_first(), first)
    with pytest.raises(FileNotFoundError):
        cache.advance()
    torch.testing.assert_close(cache.load(), hidden)


def test_import_boundaries():
    root = Path(__file__).resolve().parents[1]
    library = root / "src" / "any2rwkv"
    architecture_packages = {"tmix", "cmix", "emb_lmhead", "hc"}
    rules = [
        (list((library / "utils").rglob("*.py")), architecture_packages),
        (
            [
                path
                for domain in architecture_packages - {"tmix"}
                for path in (library / domain).rglob("*.py")
            ],
            {"tmix"},
        ),
        (
            [
                library / "tmix" / file
                for file in ("gqa2rwkv.py", "mla2rwkv.py", "kda2rwkv.py", "qsa2gqa.py")
            ]
            + list((root / "examples").rglob("*.py")),
            {"tmix.gdn2rwkv"},
        ),
    ]
    violations = []
    for paths, forbidden in rules:
        for path in paths:
            package = (
                "any2rwkv." + ".".join(path.parent.relative_to(library).parts)
                if path.is_relative_to(library)
                else ".".join(path.parent.relative_to(root).parts)
            )
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Import):
                    imported = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    module = resolve_name("." * node.level + (node.module or ""), package)
                    imported = [module, *(f"{module}.{alias.name}" for alias in node.names)]
                else:
                    continue
                for module in imported:
                    if any(
                        module == f"any2rwkv.{domain}" or module.startswith(f"any2rwkv.{domain}.")
                        for domain in forbidden
                    ):
                        violations.append(
                            f"{path.relative_to(root)}:{node.lineno} imports {module}"
                        )
    assert not violations, "\n".join(violations)


def test_distillation_rolls_back_to_best_validation_epoch():
    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)
    inputs = torch.ones(4, 1)
    summary = fit_outputs(
        model,
        [(inputs, 2 * inputs)],
        model,
        val_pairs=[(inputs, inputs)],
        config=DistillConfig(epochs=5, patience=1, lr=0.1),
    )
    assert summary.val_nmse == 0.0
    assert summary.best_epoch == 0
    assert summary.steps == 2
    torch.testing.assert_close(model.weight, torch.ones_like(model.weight))


def _fit_outputs_distributed_worker(rank, rendezvous):
    torch.set_num_threads(1)
    inputs = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]], [[-1.0, 0.0]], [[0.0, -1.0]]])
    targets = inputs.roll(1, dims=-1)
    train = list(zip(inputs.split(1), targets.split(1), strict=True))
    validation = train[-1:]

    def fit(pairs, val_pairs, batch_size, *, distributed=False, sharded=False, custom=False):
        model = nn.Linear(2, 2, bias=False)
        model.register_parameter("unused", nn.Parameter(torch.ones(1)))
        with torch.no_grad():
            model.weight.copy_(torch.eye(2))

        def accept(candidate):
            assert not distributed or rank == 0
            return candidate.weight[0, 1] <= 0.06

        def loss_fn(prediction, expected):
            return (prediction - expected).square().mean()

        summary = fit_outputs(
            model, pairs, model, val_pairs=val_pairs, sharded=sharded, accept=accept,
            loss_fn=loss_fn if custom else None,
            config=DistillConfig(batch_size=batch_size, epochs=3, lr=0.04, patience=1),
        )
        torch.testing.assert_close(model.unused, torch.ones(1), rtol=0, atol=0)
        return model.weight.detach(), asdict(summary)

    serial = [(fit([(inputs, targets)], validation, 2, custom=custom), custom)
              for custom in (False, True)]
    dist.init_process_group(
        "gloo", init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=30),
    )
    try:
        for (expected_weight, expected_summary), custom in serial:
            for sharded in (False, True):
                pairs = train[rank::2] if sharded else train
                val_pairs = validation[rank::2] if sharded else validation
                weight, summary = fit(
                    pairs, val_pairs, 1, distributed=True, sharded=sharded, custom=custom,
                )
                torch.testing.assert_close(weight, expected_weight)
                assert summary == pytest.approx(expected_summary)

        for pairs in (train[:1], train[:3]):
            weight, summary = fit(
                pairs[rank::2], validation[rank::2], 1, distributed=True, sharded=True,
            )
            replicas = [None, None]
            dist.all_gather_object(replicas, (weight.tolist(), summary))
            assert replicas[0] == replicas[1]
            assert summary["steps"] >= (len(pairs) + 1) // 2
    finally:
        dist.destroy_process_group()


def test_distributed_fit_outputs(tmp_path):
    torch.multiprocessing.spawn(
        _fit_outputs_distributed_worker, args=((tmp_path / "fit-rendezvous").as_uri(),), nprocs=2,
    )


def test_streaming_normal_equations_match_dense_and_batched_solutions():
    from any2rwkv.utils.math_ops import least_squares, streaming_least_squares

    generator = torch.Generator().manual_seed(9)
    design = torch.randn(3, 43, 7, generator=generator)
    target = torch.randn(3, 43, 5, generator=generator)
    chunks = list(zip(design.split(8, dim=1), target.split(8, dim=1), strict=True))
    streamed = streaming_least_squares(iter(chunks))
    expected = torch.stack([least_squares(x, y) for x, y in zip(design, target, strict=True)])
    torch.testing.assert_close(streamed, expected)
    torch.testing.assert_close(
        streaming_least_squares((x[0], y[0]) for x, y in chunks), expected[0]
    )


def test_streaming_channel_affine_recovers_near_constant_channels():
    from any2rwkv.utils.math_ops import streaming_channel_affine

    offset = (torch.arange(18, dtype=torch.float32) - 9) * 2**-23
    actual = torch.stack((1 + offset, -4 + 8 * offset, torch.ones_like(offset)), dim=1)
    expected_weight = torch.tensor([3.0, -2.0, 0.0])
    expected_bias = torch.tensor([-3.0, -8.0, 1.5])
    expected = (actual.double() * expected_weight + expected_bias).float()
    scale = torch.tensor([0.0] * 4 + [0.5, -2.0] * 7)[:, None].expand_as(actual)
    for scales in (None, scale):
        target = expected if scales is None else expected * scales
        chunks = (slice(0, 4), slice(4, 11), slice(11, None))
        weight, bias = streaming_channel_affine(
            (actual[part], target[part], None if scales is None else scales[part])
            for part in chunks
        )
        torch.testing.assert_close(weight, expected_weight)
        torch.testing.assert_close(bias, expected_bias)
