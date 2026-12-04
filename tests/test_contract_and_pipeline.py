import pytest
import torch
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
