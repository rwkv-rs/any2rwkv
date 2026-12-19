import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5Attention,
    Qwen3_5GatedDeltaNet,
    apply_rotary_pos_emb,
)
from transformers.models.rwkv.configuration_rwkv import RwkvConfig
from transformers.models.rwkv.modeling_rwkv import RwkvAttention, load_flash_rwkv2

from any2rwkv.tmix import (
    GDN2RWKVSurgeon,
    GQA2RWKVSurgeon,
    KDA2RWKVSurgeon,
    MLA2RWKVSurgeon,
    gdn2rwkv,
)
from any2rwkv.tmix.base import (
    GaugeRwkvAttention,
    HybridSwaRwkvAttention,
    absorb_output_residual,
    initialize_controls,
    prepare_wkv,
    readout,
    rebalance_rwkv_gauge,
    rwkv_forward,
    rwkv_reference,
    wkv_features,
)
from any2rwkv.tmix.gqa2rwkv import (
    _fit_frontend_controls,
    _positive_prototypes,
    _prefix_write_probability,
    evaluate_gqa_recall,
    exact_gqa_attention,
    require_gqa_acceptance,
)
from any2rwkv.tmix.kda2rwkv import kda_to_dplr
from any2rwkv.tmix.qsa2gqa import DenseGQA
from any2rwkv.tmix.qsa2rwkv import QSA2RWKVSurgeon
from any2rwkv.utils import SurgeryIncompleteWarning
from any2rwkv.utils.math_ops import solve_normal_equations


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rebalance_preserves_epsilon_shortcut_and_value_residual(dtype):
    torch.manual_seed(17)
    config = RwkvConfig(hidden_size=128, head_size=64, group_norm_epsilon=0.003)
    first_layer, next_layer = (GaugeRwkvAttention(config, i).to(dtype) for i in range(2))
    with torch.no_grad():
        for layer in (first_layer, next_layer):
            initialize_controls(layer)
            layer.r_proj.weight[:64].mul_(0.001)
            layer.r_proj.weight[64:].mul_(0.008)
            layer.r_k.uniform_(-0.5, 0.5)
        next_layer.v0.fill_(2)
    hidden = torch.randn(2, 8, 128).to(dtype)

    def run():
        mixed, first, *_ = rwkv_reference(first_layer, hidden)
        output, *_ = rwkv_reference(next_layer, hidden + mixed, first)
        grad, = torch.autograd.grad(output.float().square().mean(), next_layer.r_proj.weight)
        return output, first, grad

    before, first_before, grad_before = run()
    for layer in (first_layer, next_layer):
        rebalance_rwkv_gauge(layer)
    after, first_after, grad_after = run()
    torch.testing.assert_close(first_after, first_before, atol=0, rtol=0)
    tolerance = 1e-6 if dtype == torch.float32 else 1e-3
    torch.testing.assert_close(after, before, atol=tolerance, rtol=0)
    assert grad_after.norm() * 10 < grad_before.norm()
    for layer in (first_layer, next_layer):
        rms = layer.r_proj.weight.float().reshape(2, -1).square().mean(-1).sqrt()
        torch.testing.assert_close(
            rms, torch.full_like(rms, 0.02), rtol=1e-6 if dtype == torch.float32 else 0.415, atol=0
        )


def test_value_residual_initialization_preserves_forward_and_enables_v2_gradient():
    torch.manual_seed(29)
    target = GaugeRwkvAttention(RwkvConfig(hidden_size=64, head_size=64), 1)
    hidden, v_first = torch.randn(2, 2, 5, 64)
    rng = torch.random.get_rng_state()
    initialize_controls(target)
    first_factor = target.v1.detach().clone()
    assert torch.equal(rng, torch.random.get_rng_state())
    assert target.v2.count_nonzero() == 0

    output, _ = rwkv_forward(target, hidden, v_first)
    grad, = torch.autograd.grad(output.square().mean(), target.v2)
    assert grad.count_nonzero() > 0
    with torch.no_grad():
        target.v1.zero_()
        zero_factor_output, _ = rwkv_forward(target, hidden, v_first)
    torch.testing.assert_close(output, zero_factor_output, atol=0, rtol=0)
    initialize_controls(target)
    torch.testing.assert_close(target.v1, first_factor, atol=0, rtol=0)


@pytest.mark.parametrize("groups", [1, 2, 3])
@torch.no_grad()
def test_gdn_source_endpoint_and_canonical_contract(groups):
    source = Qwen3_5GatedDeltaNet(
        Qwen3_5TextConfig(
            hidden_size=32,
            num_hidden_layers=1,
            layer_types=["linear_attention"],
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_num_key_heads=2,
            linear_num_value_heads=2 * groups,
        ),
        0,
    ).eval()
    hidden = torch.randn(2, 5, 32)
    surgeon = GDN2RWKVSurgeon()
    spec = surgeon.step0_load_architecture(source)
    state = surgeon.step1_math_init(source, spec, hidden)
    scaffold = state.module
    assert spec.target.tmix_hidden_size == 256 * groups
    assert spec.target.g1.shape[1] == 2 * source.value_dim
    assert spec.target.g2[source.value_dim :].count_nonzero() == 0
    metrics = state.reports[0].metrics
    assert not metrics["D11_shifted_gate_adopted"]
    assert metrics["D4_v_als_nmse"] == metrics["D4_v_closed_nmse"]
    torch.testing.assert_close(scaffold(hidden)[0], source(hidden), atol=1e-5, rtol=1e-3)
    torch.testing.assert_close(
        spec.target.k_proj.weight.reshape(2, groups, 128, 32),
        spec.target.k_proj.weight.reshape(2, groups, 128, 32)[:, :1].expand(-1, groups, -1, -1),
    )
    with pytest.warns(SurgeryIncompleteWarning, match="source.conv1d.weight"):
        surgeon.check_progress(state, spec)
    scaffold.set_lambdas()
    torch.testing.assert_close(scaffold(hidden)[0], rwkv_reference(spec.target, hidden)[0])
    final = surgeon.step3_absorb_error(state, source, hidden)
    assert surgeon.check_progress(final, spec, strict=True).is_complete


@torch.no_grad()
def test_gdn_validated_layer_zero_als_and_shifted_gate():
    torch.manual_seed(71)
    source = Qwen3_5GatedDeltaNet(
        Qwen3_5TextConfig(
            hidden_size=16,
            num_hidden_layers=1,
            layer_types=["linear_attention"],
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_num_key_heads=1,
            linear_num_value_heads=1,
        ),
        0,
    ).eval()
    source.A_log.fill_(-1)
    source.conv1d.weight[..., -1].fill_(1)
    hidden = torch.randn(8, 64, 16) + 0.4
    surgeon = GDN2RWKVSurgeon()
    spec = surgeon.step0_load_architecture(source)
    state = surgeon.step1_math_init(source, spec, hidden)
    metrics = state.reports[0].metrics
    assert metrics["D11_shifted_gate_adopted"]
    assert metrics["D11_shifted_gate_nmse"] < metrics["D11_diagonal_gate_nmse"]
    assert metrics["D4_v_als_nmse"] < metrics["D4_v_closed_nmse"]
    assert metrics["D4_q_direction_als_nmse"] <= metrics["D4_q_direction_closed_nmse"]
    assert metrics["D4_k_direction_als_nmse"] <= metrics["D4_k_direction_closed_nmse"]
    assert not torch.equal(spec.target.g1[:, :128], spec.target.g1[:, 128:])
    assert spec.target.g2[128:].count_nonzero() > 0


@torch.no_grad()
def test_gdn_partial_transfer_keeps_erase_contracting():
    source = Qwen3_5GatedDeltaNet(
        Qwen3_5TextConfig(
            hidden_size=16,
            num_hidden_layers=1,
            layer_types=["linear_attention"],
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_num_key_heads=1,
            linear_num_value_heads=1,
        ),
        0,
    ).eval()
    source.in_proj_qkv.weight.fill_(0.05)
    source.conv1d.weight.zero_()
    source.conv1d.weight[..., -1].fill_(1)
    hidden = torch.ones(1, 192, 16)
    surgeon = GDN2RWKVSurgeon()
    spec = surgeon.step0_load_architecture(source)
    state = surgeon.step1_math_init(source, spec, hidden)
    target = spec.target
    target.k_proj.weight.fill_(-0.05)
    target.x_k.zero_()
    target.a0.fill_(12)
    target.a1.zero_()
    target.w0.fill_(-24)
    target.w1.zero_()
    state.module.set_lambdas(0.0, lambda_a=1.0, lambda_w=1.0)
    assert torch.isfinite(state.module(hidden)[0]).all()


def _gdn(value_heads=1):
    return Qwen3_5GatedDeltaNet(
        Qwen3_5TextConfig(
            hidden_size=8,
            num_hidden_layers=1,
            layer_types=["linear_attention"],
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_num_key_heads=1,
            linear_num_value_heads=value_heads,
        ),
        0,
    ).eval()


@torch.no_grad()
def test_gdn_write_grid_uses_fitted_erase_and_held_out_outer_products():
    torch.manual_seed(2)
    source = _gdn(value_heads=2)
    source.A_log.fill_(1)
    source.in_proj_a.weight.mul_(3)
    hidden = torch.randn(5, 8, 8) + 0.4
    surgeon = GDN2RWKVSurgeon()
    spec = surgeon.step0_load_architecture(source)
    state = surgeon.step1_math_init(source, spec, hidden)
    target = state.module.canonical

    _, k, v, beta, _, _ = gdn2rwkv._gdn_parts(source, hidden)
    teacher_key = beta * k * (k.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
    teacher_write = teacher_key.unsqueeze(-1) * v.unsqueeze(-2)
    weight, mix = gdn2rwkv._closed_shift(source, slice(2 * source.key_dim, None))
    closed_value = gdn2rwkv._apply_shift(hidden, weight, mix).reshape_as(v)
    grid = torch.linspace(0, 1, 5)
    saved_ka = target.k_a.clone()
    losses = []
    for ka in grid:
        target.k_a.fill_(ka)
        _, _, key, *_ = prepare_wkv(target, hidden, None)
        closed_write = key.reshape_as(k).unsqueeze(-1) * closed_value.unsqueeze(-2)
        axes = (0, 1, 3, 4)
        gain = (closed_write[:-1] * teacher_write[:-1]).sum(axes) / (
            closed_write[:-1].square().sum(axes)
        )
        error = closed_write[-1:] * gain[None, None, :, None, None] - teacher_write[-1:]
        losses.append(error.square().sum(axes))
    target.k_a.copy_(saved_ka)
    losses = torch.stack(losses)
    chosen = grid[losses.argmin(0)]
    torch.testing.assert_close(saved_ka.view(2, 128), chosen[:, None].expand(-1, 128))

    _, _, key, value, *_ = prepare_wkv(target, hidden[-1:], None)
    student_write = key.reshape_as(k[-1:]).unsqueeze(-1) * value.reshape_as(v[-1:]).unsqueeze(-2)
    energy = teacher_write[-1:].square().sum()
    closed_nmse = losses.min(0).values.sum() / energy
    fitted_nmse = (student_write - teacher_write[-1:]).square().sum() / energy
    assert fitted_nmse <= closed_nmse + 1e-6
    metrics = state.reports[0].metrics
    assert metrics["D4_v_closed_nmse"] == pytest.approx(closed_nmse.item())
    assert metrics["D4_v_als_nmse"] == pytest.approx(fitted_nmse.item())


def test_gdn_value_als_uses_each_heads_write_norm():
    hidden = torch.ones(4, 1, 1)
    teacher = torch.tensor([[0.0, 10.0], [0.0, 0.0], [10.0, 0.0], [8.0, 8.0]])[:, None, :, None]
    rows = torch.tensor([[1.0, 2.0], [1.0, 1.0], [2.0, 1.0], [1.0, 1.0]])[:, None, :]
    (weight, mu), baseline, refined = gdn2rwkv._fit_shift_als(
        hidden, teacher, torch.zeros(2, 1), torch.zeros(1), row_weights=rows, steps=1
    )
    fitted = gdn2rwkv._apply_shift(hidden[-1:], weight, mu).reshape_as(teacher[-1:])
    # The weighted training mean is 40 / 6 for both heads.
    torch.testing.assert_close(fitted, torch.full_like(fitted, 40 / 6))
    assert refined < baseline


def test_gdn_shift_als_scores_baseline_and_candidate_in_bfloat16():
    hidden = torch.tensor([[[1.0], [2.0], [-3.0]]] * 3, dtype=torch.bfloat16)
    weight, mu = torch.tensor([[1.003]]), torch.tensor([0.503])
    inputs = hidden.float()
    teacher = F.linear(inputs + (F.pad(inputs[:, :-1], (0, 0, 1, 0)) - inputs) * mu, weight)
    (fitted_weight, fitted_mu), baseline, refined = gdn2rwkv._fit_shift_als(
        hidden, teacher.unsqueeze(-2), weight, mu
    )

    def error(w, mix):
        prediction = gdn2rwkv._apply_shift(hidden[-1:], w.bfloat16(), mix.bfloat16())
        return (prediction - teacher[-1:]).square().mean() / teacher[-1:].square().mean()

    assert baseline == pytest.approx(error(weight, mu).item())
    assert refined == pytest.approx(error(fitted_weight, fitted_mu).item())
    assert refined <= baseline


@pytest.mark.parametrize(
    ("device", "dtype"),
    [
        ("cpu", torch.float32),
        pytest.param(
            "cuda",
            torch.bfloat16,
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="FlashRWKV2 requires CUDA"
            ),
        ),
    ],
)
@torch.no_grad()
def test_gdn_homotopy_converges_with_channelwise_erase(device, dtype):
    torch.manual_seed(11)
    source = _gdn().to(device=device, dtype=dtype)
    target = GDN2RWKVSurgeon().step0_load_architecture(source).target
    initialize_controls(target)
    target.a0.copy_(torch.linspace(-4, 4, 128).reshape_as(target.a0))
    target.a1.normal_(std=0.25)
    target.a2.normal_(std=0.25)
    target.x_a.fill_(0.3)
    target.w0.fill_(-4)
    target.k_a.fill_(0.25)
    target.r_k.fill_(0.05)
    rebalance_rwkv_gauge(target)
    hidden = torch.randn(2, 12, 8, device=device, dtype=dtype)
    scaffold = gdn2rwkv.GDNScaffoldTimeMix(source, target)
    expected, first = rwkv_forward(target, hidden)
    scaffold.set_lambdas(1.0 - (1e-9 if device == "cuda" else 1e-7))
    output, scaffold_first = scaffold(hidden)
    if device == "cuda":
        torch.testing.assert_close(output, expected, atol=0, rtol=0)
    else:
        torch.testing.assert_close(output, expected, atol=5e-6, rtol=1e-4)
    torch.testing.assert_close(scaffold_first, first, atol=0, rtol=0)


def test_gdn_audit_ablations_share_the_teacher_backend(monkeypatch):
    original = gdn2rwkv._gdn_raw
    backends = []

    def record_backend(*args, flash=True):
        backends.append(flash)
        return original(*args, flash=flash)

    monkeypatch.setattr(gdn2rwkv, "_gdn_raw", record_backend)
    report = GDN2RWKVSurgeon().step5_collect_metrics(_gdn(), None, torch.randn(2, 5, 8))
    assert {"D1_two_taps", "D2_no_silu", "D3_no_bias", "D4_closed_front"} <= report.metrics.keys()
    assert backends[:4] == [False] * 4
    assert backends[-1] is False


def _gqa():
    return Qwen3_5Attention(
        Qwen3_5TextConfig(
            hidden_size=32,
            num_hidden_layers=1,
            layer_types=["full_attention"],
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=256,
        ),
        0,
    ).eval()


@pytest.mark.parametrize("window", [1, 16])
@torch.no_grad()
def test_salience_partition_and_displaced_sources(window):
    torch.manual_seed(412)
    sink, capacity, length = 4, 8, 85
    mixer = HybridSwaRwkvAttention(
        RwkvConfig(hidden_size=256, head_size=64), 0, num_kv_heads=2,
        sliding_window_size=window, attention_sink_size=sink, recurrent_on_eviction=True,
        dual_recurrent_state=True, heavy_hitter_slots=capacity, recurrent_shortcut=False,
    )
    initialize_controls(mixer)
    hidden = torch.randn(2, length, 256)
    pos = torch.arange(length).expand(len(hidden), -1)
    inputs, gate, _, q, k, v, _, _, data = mixer._frontend_inputs(
        hidden, pos, None, return_salience=True,
    )
    scores = (q.transpose(1, 2) @ k.transpose(1, 2).repeat_interleave(2, 1).mT) / 8
    delta = pos[0, :, None] - pos[0]
    local = (delta >= 0) & ((delta < window) | (pos[0] < sink))
    probs = scores.masked_fill(~local, -torch.inf).softmax(-1)
    received = probs.masked_fill((delta <= 0) | (delta >= window), 0)
    received = received.unflatten(1, (2, 2)).sum(2).sum(2)
    salient = data.trace.mask(pos)
    writes = data.trace.writes
    written = torch.zeros_like(received, dtype=torch.long)
    slots = torch.full((2, 2, capacity), -1)
    priorities = torch.full_like(slots, -1.0, dtype=torch.float32)
    for t in range(length):
        if t >= window + sink:
            minimum, index = priorities.min(-1, keepdim=True)
            score = received[:, :, t - window, None]
            accept = score > minimum
            old = slots.gather(2, index)
            source = torch.where(accept, old, t - window)
            slots.scatter_(2, index, torch.where(accept, t - window, old))
            priorities.scatter_(2, index, torch.where(accept, score, minimum))
        if t < mixer.recurrent_start:
            assert (writes[:, :, t] == -1).all()
        else:
            assert torch.equal(writes[:, :, t:t + 1], source + capacity + window)
            written.scatter_add_(2, source, torch.ones_like(source))
            for native, selected in ((k, data.key), (v, data.value)):
                src = source[..., None].expand(-1, -1, -1, 64)
                expected = native.transpose(1, 2).gather(2, src).squeeze(2)
                assert torch.equal(selected[:, t], expected)
        partition = written + salient[:, :, t].long() + local[t].long()
        assert (partition == (pos[0] <= t).long()).all()
    assert torch.equal(data.trace.final - window - capacity, slots)
    torch.testing.assert_close(data.trace.scores, priorities)
    if window == 1:
        # All scores tie at zero. Fill slots in order and never replace on equality.
        assert (slots == torch.arange(sink, sink + capacity)).all()
    assert inputs[1][:, :mixer.recurrent_start].isneginf().all()
    assert all(not t[:, :mixer.recurrent_start].count_nonzero() for t in inputs[2:])
    exact = local | salient.repeat_interleave(2, 1)
    logits = scores.masked_fill(~exact, -torch.inf)
    expected = (logits.softmax(-1) @ v.transpose(1, 2).repeat_interleave(2, 1)).transpose(1, 2)
    torch.testing.assert_close(data.local, expected)
    torch.testing.assert_close(data.log_z, logits.logsumexp(-1).transpose(1, 2))
    full = mixer.o_proj(expected.flatten(2) * gate)
    torch.testing.assert_close(
        mixer(hidden)[0][:, :mixer.recurrent_start], full[:, :mixer.recurrent_start],
    )


@torch.no_grad()
def test_positive_prototypes_cluster_in_key_covariance_metric():
    mixer = HybridSwaRwkvAttention(
        RwkvConfig(hidden_size=256, head_size=256), 0,
        sliding_window_size=1024, attention_sink_size=4, dual_recurrent_state=True,
    )
    initial = mixer.kernel_state_p.clone()
    initialize_controls(mixer)
    assert torch.equal(initial, mixer.kernel_state_p)
    assert mixer.kernel_state_res_logit.item() == -10
    # Only channel zero varies in the keys. In Euclidean distance the large
    # second channel would split each pair across different clusters.
    query = torch.zeros(1, 512, 1, 256)
    query[0, :, 0, 0] = torch.arange(256).repeat_interleave(2)
    query[0, :, 0, 1] = torch.tensor([1000, -1000, -1000, 1000]).repeat(128)
    key = torch.ones(1, 2, 1, 256)
    key[:, 0, :, 0] = -1
    _positive_prototypes(mixer, [SimpleNamespace(query=query, key=key)])
    torch.testing.assert_close(mixer.kernel_state_mu_k, key.mean((0, 1)))
    centers = query.reshape(256, 2, 256).mean(1)
    torch.testing.assert_close(mixer.kernel_state_p[0], centers)
    torch.testing.assert_close(mixer.kernel_state_wq[0], centers.T / 16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlashRWKV2 requires CUDA")
def test_dual_recurrent_state_packed_flash_forward_and_backward():
    torch.manual_seed(88)
    h, d = 2, 256
    mixer = HybridSwaRwkvAttention(
        RwkvConfig(hidden_size=256, tmix_hidden_size=h * d, head_size=d), 0,
        sliding_window_size=1024, attention_sink_size=4,
        recurrent_on_eviction=True, dual_recurrent_state=True,
    ).cuda()
    initialize_controls(mixer)
    shape = (1, 257, h, d)
    q, k, v = torch.randn(3, *shape, device="cuda").requires_grad_().unbind()
    with torch.no_grad():
        mixer.kernel_state_p.normal_(std=0.7)
        mixer.kernel_state_wq.normal_(std=0.05)
        mixer.kernel_state_b.fill_(25)
    pi, scale = mixer._positive_query(q)
    phi = mixer._positive_key(k)
    assert (phi > 0).all() and (scale == 20).all()
    torch.testing.assert_close(pi.sum(-1), torch.ones_like(scale))
    x = torch.randn(6, 1, 257, h * d, device="cuda", dtype=torch.bfloat16) * 0.03
    inputs = x.requires_grad_().unbind()
    native = v.bfloat16()
    packed, _ = mixer._scan(inputs, inputs[0], positive=(pi, phi, native))
    bank0, _ = mixer._scan(inputs, inputs[0])
    zero = torch.zeros_like(inputs[0])
    bank1 = load_flash_rwkv2().pretrain_tmix_wkv7_recurrent_bf16(
        pi.flatten(-2).bfloat16(), zero, phi.flatten(-2).bfloat16(), native.flatten(-2),
        zero, zero, head_size=d, decay_bias=torch.full_like(mixer.w0.flatten(), -100),
        decay_scale=mixer.config.decay_scale,
    )
    separate = torch.cat((bank0, bank1), dim=-1)
    torch.testing.assert_close(packed, separate, rtol=0, atol=0)
    raw = packed[..., h * d:].view(shape)
    read, log_plus, z = mixer._positive_read(pi, scale, phi, raw, None, False)
    scores = (pi.transpose(1, 2) @ phi.transpose(1, 2).mT).tril()
    weights = scores / scores.sum(-1, keepdim=True)
    dense = (weights @ native.float().transpose(1, 2)).transpose(1, 2)
    assert (read - dense).norm() < 0.005 * dense.norm()
    torch.testing.assert_close(z, phi.sum(1))
    torch.testing.assert_close(log_plus, scale + scores.sum(-1).transpose(1, 2).log())
    params = (x, mixer.w0, q, k, v, mixer.kernel_state_p, mixer.kernel_state_wq)
    grad = torch.randn_like(packed)
    actual = torch.autograd.grad(packed, params, grad, retain_graph=True)
    expected = torch.autograd.grad(separate, params, grad)
    for a, b in zip(actual, expected, strict=True):
        assert a.isfinite().all() and a.norm() > 0
        assert (a.float() - b.float()).norm() < 0.005 * b.float().norm()


@pytest.mark.parametrize("eviction", [False, True])
def test_far_retrieval_zero_init_and_first_gradients(eviction):
    torch.manual_seed(73)
    source = _gqa()
    hidden = torch.randn(4, 24, source.config.hidden_size)
    frontend = {
        "sliding_window_size": 8, "attention_sink_size": 2, "qk_norm": True,
        "rope_config": source.config.to_dict(), "recurrent_on_eviction": eviction,
        "recurrent_shortcut": False,
    }
    baseline = GQA2RWKVSurgeon(frontend_kwargs=frontend, dynamic_init=False)
    reference = baseline.step0_load_architecture(source)
    baseline.step1_math_init(source, reference, hidden)
    surgeon = GQA2RWKVSurgeon(frontend_kwargs=frontend | {
        "recurrent_q_rank": 8, "recurrent_write_gate": True, "recurrent_router_stats": True,
        "recurrent_readout_rank": 8,
    }, dynamic_init=False)
    spec = surgeon.step0_load_architecture(source)
    target = spec.target
    initial_down = target.recurrent_q_down.detach().clone()
    readout = (target.recurrent_readout_a, target.recurrent_readout_c)
    initial_readout = [p.detach().clone() for p in readout]
    surgeon.step1_math_init(source, spec, hidden)
    assert initial_down.shape == (2, 256, 8) and torch.equal(target.recurrent_q_down, initial_down)
    assert not torch.equal(*readout)
    for param, initial in zip(readout, initial_readout, strict=True):
        assert param.shape == (2, 256, 8) and torch.equal(param, initial)
    params = (
        target.recurrent_q_up, target.recurrent_write_gate.weight,
        target.recurrent_write_gate.bias, target.recurrent_router_stats, target.recurrent_readout_b,
    )
    assert all(p.count_nonzero() == 0 for p in params)
    actual, first = target(hidden)
    with torch.no_grad():
        expected, expected_first = reference.target(hidden)
    assert torch.equal(actual, expected) and torch.equal(first, expected_first)
    actual.square().mean().backward()
    for p in params:
        assert p.grad.isfinite().all() and p.grad.count_nonzero() > 0
    assert (target.recurrent_router_stats.grad.abs().sum(0) > 0).all()
    assert all(p.grad.count_nonzero() == 0 for p in readout)
    with torch.no_grad():
        target.recurrent_readout_b.add_(target.recurrent_readout_b.grad.sign(), alpha=-0.01)
    grads = torch.autograd.grad(target(hidden)[0].square().mean(), readout)
    assert all(grad.isfinite().all() and grad.count_nonzero() > 0 for grad in grads)


@pytest.mark.parametrize("recurrent_rope", [True, False])
@torch.no_grad()
def test_far_query_and_write_gate_preserve_local_and_erase(recurrent_rope):
    torch.manual_seed(57)
    source = _gqa()
    target = GQA2RWKVSurgeon(frontend_kwargs={
        "sliding_window_size": 4, "qk_norm": True, "rope_config": source.config.to_dict(),
        "recurrent_rope": recurrent_rope, "recurrent_q_rank": 8, "recurrent_write_gate": True,
    }).step0_load_architecture(source).target
    initialize_controls(target)
    hidden = torch.randn(2, 11, 32)
    pos = torch.arange(hidden.size(1))[None]
    baseline, _, _, local_q, local_k, *_ = target._frontend_inputs(hidden, pos, None)
    target.recurrent_q_up.normal_(std=0.2)
    target.recurrent_write_gate.weight.normal_(std=0.2)
    target.recurrent_write_gate.bias.normal_()
    inputs, _, _, q, k, *_ = target._frontend_inputs(hidden, pos, None)
    assert torch.equal(q, local_q) and torch.equal(k, local_k)
    for index in (1, 3, 4, 5):
        assert torch.equal(inputs[index], baseline[index])
    query = target.q_norm(target.r_proj(hidden).unflatten(-1, (2, 256)))
    adapted = torch.stack([
        head + F.silu(head @ down) @ up
        for head, down, up in zip(
            query.unbind(2), target.recurrent_q_down, target.recurrent_q_up, strict=True,
        )
    ], dim=2)
    if recurrent_rope:
        rotary = target.rotary(hidden, pos)
        assert rotary[0].size(-1) == 64
        adapted, _ = apply_rotary_pos_emb(adapted, k, *rotary, unsqueeze_dim=2)
    torch.testing.assert_close(inputs[0], adapted.flatten(-2))
    ctrl = torch.cat(((hidden @ target.w1).tanh(), hidden @ target.a1), dim=-1)
    omega = 2 * target.recurrent_write_gate(ctrl).sigmoid()
    torch.testing.assert_close(inputs[2], baseline[2] * omega.repeat_interleave(256, dim=-1))


@torch.no_grad()
def test_recurrent_router_statistics_match_masked_attention_and_raw_read():
    torch.manual_seed(93)
    target = HybridSwaRwkvAttention(
        RwkvConfig(hidden_size=128, head_size=64), 0, sliding_window_size=3, attention_sink_size=1,
        num_kv_heads=1, recurrent_on_eviction=True, recurrent_shortcut=False,
        recurrent_router_stats=True,
    )
    initialize_controls(target)
    target.recurrent_router_stats.normal_()
    hidden = torch.randn(2, 9, 128)
    pos = torch.arange(9).expand(2, -1)
    mask = pos < torch.tensor([[9], [6]])
    inputs, gate, _, q, k, v, *_ = target._frontend_inputs(hidden, pos, None)
    local, log_z = target._local_attention(q, k, v, pos, mask, None)
    scores = torch.einsum("bthd,bsd->bths", q, k.squeeze(2)) / 8
    delta = pos[:, :, None] - pos[:, None, :]
    valid = (delta >= 0) & ((delta < 3) | (pos[:, None, :] == 0))
    expected = scores.masked_fill(~valid[:, :, None], -torch.inf).logsumexp(-1)
    torch.testing.assert_close(log_z, expected.masked_fill(~mask.unsqueeze(-1), 0))

    raw, _ = target._scan(inputs, hidden, mask=mask)
    far = target.g_norm(raw.flatten(0, 1).flatten(1)).reshape_as(local)
    z, n, r = target.recurrent_router_stats.unbind(-1)
    logits = z * expected + n * (pos - 3).clamp_min(0).float().log1p().unsqueeze(-1)
    logits += r * (raw.square().mean(-1) + 1e-6).sqrt().log1p()
    alpha = logits.sigmoid() * (pos >= 4).unsqueeze(-1)
    mixed = local.lerp(far, alpha.unsqueeze(-1))
    output = target.o_proj(mixed.flatten(-2) * gate)
    actual = target(hidden, attention_mask=mask)[0]
    torch.testing.assert_close(actual, output.masked_fill(~mask.unsqueeze(-1), 0))


@pytest.mark.parametrize("recurrent_rope", [True, False])
@torch.no_grad()
def test_eviction_only_scan_writes_exact_complement(recurrent_rope):
    torch.manual_seed(39)
    source = _gqa()
    window, sink = 5, 2
    surgeon = GQA2RWKVSurgeon(layer_idx=1, frontend_kwargs={
        "sliding_window_size": window, "attention_sink_size": sink, "qk_norm": True,
        "rope_config": source.config.to_dict(), "recurrent_agqa_rank": 8,
        "recurrent_on_eviction": True, "recurrent_rope": recurrent_rope,
        "recurrent_shortcut": False,
    })
    target = surgeon.step0_load_architecture(source).target
    initialize_controls(target)
    target.w2.normal_(std=0.2)
    target.a2.normal_(std=0.2)
    target.recurrent_k_up.weight.normal_(std=0.1)
    target.recurrent_v_up.weight.normal_(std=0.1)
    target.r_k.fill_(5)
    target.v0.fill_(5)
    hidden = torch.randn(2, 17, 32)
    pos = torch.arange(hidden.size(1))[None]
    first = torch.randn(2, 17, 512)
    inputs, _, returned, q, k, *_ = target._frontend_inputs(hidden, pos, first)
    assert returned is first
    target.recurrent_on_eviction = False
    current, _, _, q_local, k_local, *_ = target._frontend_inputs(hidden, pos, None)
    target.recurrent_on_eviction = True
    torch.testing.assert_close(q_local, q)
    torch.testing.assert_close(k_local, k)
    unrotated = target.q_norm(target.r_proj(hidden).unflatten(-1, (2, 256)))
    torch.testing.assert_close(inputs[0], (q if recurrent_rope else unrotated).flatten(-2))
    start = window + sink
    assert inputs[1][:, :start].isneginf().all()
    assert all(t[:, :start].count_nonzero() == 0 for t in inputs[2:])
    for delayed, original in zip(inputs[1:], current[1:], strict=True):
        torch.testing.assert_close(delayed[:, start:], original[:, sink:-window], rtol=0, atol=0)

    raw, state = target._scan(inputs, hidden)
    assert raw[:, :start].count_nonzero() == 0
    changed = hidden.clone()
    changed[:, :sink] += 8
    changed[:, -window:-1] -= 6
    perturbed = target._frontend_inputs(changed, pos, first)[0]
    new_raw, new_state = target._scan(perturbed, changed)
    assert torch.equal(new_state, state) and torch.equal(new_raw[:, -1], raw[:, -1])
    changed[:, sink] += 7
    perturbed = target._frontend_inputs(changed, pos, first)[0]
    assert not torch.equal(target._scan(perturbed, changed)[1], state)
    on = target(hidden, first)[0]
    target.recurrent_router.bias.fill_(-torch.inf)
    off = target(hidden, first)[0]
    assert torch.equal(on[:, :start], off[:, :start])
    assert not torch.equal(on[:, start], off[:, start])


@torch.no_grad()
def test_evicted_association_recall_with_and_without_far_field():
    # The two rows differ only in the value paired with the first unpinned key.
    window, sink = 1024, 2
    target = HybridSwaRwkvAttention(
        RwkvConfig(hidden_size=64, head_size=64), 0, sliding_window_size=window,
        attention_sink_size=sink, recurrent_on_eviction=True, recurrent_shortcut=False,
    )
    initialize_controls(target)
    for proj in (target.r_proj, target.k_proj, target.v_proj, target.o_proj):
        proj.weight.zero_()
    target.r_proj.weight[0, 0] = target.k_proj.weight[0, 0] = 1
    target.v_proj.weight[0, 1] = target.v_proj.weight[1, 2] = 1
    target.k_proj.weight[1, 3] = target.v_proj.weight[2, 3] = 1
    target.o_proj.weight.copy_(torch.eye(64))
    # The needle must survive 1024 recurrent writes *after* leaving the local window.
    hidden = torch.zeros(2, window + sink + 1025, 64)
    hidden[:, :, 3] = 1
    hidden[:, sink, 3] = 0
    hidden[:, [sink, -1], 0] = 1
    hidden[0, sink, 1] = hidden[1, sink, 2] = 1
    target.recurrent_router.bias.fill_(10)
    on = target(hidden)[0][:, -1]
    target.recurrent_router.bias.fill_(-torch.inf)
    off = target(hidden)[0][:, -1]
    assert on.argmax(-1).tolist() == [0, 1]
    assert torch.equal(off[0], off[1]) and off[0].argmax() == 2


@torch.no_grad()
def test_frontend_physical_half_life_and_isotropic_erase():
    target = HybridSwaRwkvAttention(
        RwkvConfig(hidden_size=32, tmix_hidden_size=320, head_size=64, decay_scale=8.0),
        0, sliding_window_size=1024, recurrent_on_eviction=True,
    )
    # Constant write frequency per head isolates the intercept on a singular design.
    controls = torch.ones(64, 32)
    write = torch.tensor([0.5, 0.4, 0.3, 0.2, 0.1]).expand(len(controls), -1)
    _fit_frontend_controls(target, controls, write)
    half_life = torch.tensor([4096, 8192, 16384, 32768, 131072], dtype=torch.float64)
    decay = target.w0.reshape(5, 64).double().sigmoid() * target.config.decay_scale
    erase = target.a0.reshape(5, 64).double().sigmoid()
    torch.testing.assert_close(math.log(2) / decay[:, 0], 2 * half_life, rtol=1e-5, atol=0)
    retention = (-decay).exp() - erase / target.head_size
    torch.testing.assert_close(
        retention.pow(half_life[:, None]), torch.full_like(retention, 0.5), rtol=1e-5, atol=0,
    )


@pytest.mark.parametrize("reject_fit", [False, True])
def test_frontend_decay_basis_survives_initialization_and_rejection(reject_fit, monkeypatch):
    torch.manual_seed(17)
    source = _gqa()
    surgeon = GQA2RWKVSurgeon(frontend_kwargs={
        "sliding_window_size": 4, "attention_sink_size": 2,
        "recurrent_on_eviction": True, "recurrent_shortcut": False,
    })
    spec = surgeon.step0_load_architecture(source)
    target = spec.target
    hidden = torch.randn(4, 20, 32)
    initialize_controls(target)
    basis = target.w1.detach().clone(), target.a1.detach().clone()
    if reject_fit:
        attempted = []

        def reject(module, minimum):
            def check():
                if module.w2.count_nonzero():
                    assert -16 <= module.w0.min() and module.w0.max() < 0
                    assert module.w2.norm(dim=0).max() <= 1 + 1e-6
                    assert module.a2.norm(dim=0).max() <= 1 + 1e-6
                    attempted.append(True)
                return False
            return check

        monkeypatch.setattr("any2rwkv.tmix.gqa2rwkv._frontend_recall_guard", reject)
        state = surgeon.step1_math_init(source, spec, hidden)
        assert attempted and not state.reports[0].metrics["frontend_11823_adopted"]
    assert torch.equal(target.w1, basis[0]) and torch.equal(target.a1, basis[1])
    assert target.w1.count_nonzero() and target.a1.count_nonzero()
    assert not target.w2.count_nonzero() and not target.a2.count_nonzero()
    params = target.w1, target.w2, target.a1, target.a2
    probe = torch.randn_like(hidden)

    def gradients():
        return torch.autograd.grad((target(hidden)[0] * probe).sum(), params)

    w1, w2, a1, a2 = gradients()
    assert not w1.count_nonzero() and not a1.count_nonzero()
    assert w2.count_nonzero() and a2.count_nonzero()
    with torch.no_grad():
        target.w2.add_(w2.sign(), alpha=-0.001)
        target.a2.add_(a2.sign(), alpha=-0.001)
    assert all(g.isfinite().all() and g.count_nonzero() for g in gradients())


@torch.no_grad()
def test_frontend_joint_fit_improves_deployed_holdout_correction():
    torch.manual_seed(42)
    source = Qwen3_5Attention(Qwen3_5TextConfig(
        hidden_size=128, num_hidden_layers=1, layer_types=["full_attention"],
        num_attention_heads=2, num_key_value_heads=1, head_dim=128,
        rope_parameters={"rope_type": "default", "rope_theta": 10000, "partial_rotary_factor": 1.0},
    ), 0)
    hidden = torch.randn(8, 40, 128)
    surgeon = GQA2RWKVSurgeon(dynamic_init=False, frontend_kwargs={
        "sliding_window_size": 8, "attention_sink_size": 2, "qk_norm": True,
        "rope_config": source.config.to_dict(),
        "recurrent_on_eviction": True, "recurrent_rope": False, "recurrent_shortcut": False,
    })
    spec = surgeon.step0_load_architecture(source)
    metrics = surgeon.step1_math_init(source, spec, hidden).reports[0].metrics
    assert metrics["frontend_far_fit_tokens"] == 6 * (40 - 10)
    holdout = hidden[6:]
    target = spec.target
    expected = exact_gqa_attention(source, holdout)[:, 10:]
    actual = target(holdout)[0][:, 10:]
    target.recurrent_router.weight.zero_()
    target.recurrent_router.bias.fill_(-torch.inf)
    local = target(holdout)[0][:, 10:]
    nmse = (actual - expected).square().sum() / (expected - local).square().sum()
    assert nmse.item() == pytest.approx(metrics["frontend_far_nmse_after"], rel=1e-5)
    assert nmse.item() < metrics["frontend_mass_correction_nmse"] < 1


@torch.no_grad()
def test_gqa_frontend_preserves_exact_prefix_and_shared_projections():
    torch.manual_seed(29)
    source = _gqa()
    source.q_norm.weight.uniform_(-0.1, 0.1)
    source.k_norm.weight.uniform_(-0.1, 0.1)
    hidden = torch.randn(3, 33, source.config.hidden_size)
    surgeon = GQA2RWKVSurgeon(frontend_kwargs={
        "sliding_window_size": 16, "attention_sink_size": 4, "qk_norm": True,
        "rope_config": source.config.to_dict(),
    })
    spec = surgeon.step0_load_architecture(source)
    state = surgeon.step1_math_init(source, spec, hidden)
    target = spec.target

    positions = torch.arange(hidden.shape[1])[None].expand(len(hidden), -1)
    expected = exact_gqa_attention(source, hidden[:, :20], position_ids=positions[:, :20])
    actual, _ = rwkv_forward(target, hidden, position_ids=positions)
    torch.testing.assert_close(actual[:, :20], expected, atol=1e-5, rtol=0)
    for name in ("r", "k", "v", "g"):
        assert getattr(target, f"x_{name}").count_nonzero() == 0
    for name in ("q_norm", "k_norm"):
        assert torch.equal(getattr(target, name).weight, getattr(source, name).weight)
    assert target.num_kv_heads == source.config.num_key_value_heads < target.num_heads
    assert torch.equal(target.k_proj.weight, source.k_proj.weight)
    assert torch.equal(target.v_proj.weight, source.v_proj.weight)
    assert torch.equal(target.o_proj.weight, source.o_proj.weight)
    assert state.reports[0].metrics["frontend_far_fit_tokens"] > 0
    assert target.recurrent_router.weight.count_nonzero() > 0


@torch.no_grad()
def test_gqa_frontend_far_agqa_zero_init_and_rotary_keys():
    torch.manual_seed(29)
    source = _gqa()
    hidden = torch.randn(3, 33, source.config.hidden_size)
    frontend = {
        "sliding_window_size": 16, "attention_sink_size": 4, "qk_norm": True,
        "rope_config": source.config.to_dict(),
    }
    baseline_surgeon = GQA2RWKVSurgeon(frontend_kwargs=frontend)
    baseline = baseline_surgeon.step0_load_architecture(source)
    baseline_surgeon.step1_math_init(source, baseline, hidden)
    surgeon = GQA2RWKVSurgeon(frontend_kwargs=frontend | {"recurrent_agqa_rank": 8})
    spec = surgeon.step0_load_architecture(source)
    target = spec.target
    down_weights = (target.recurrent_k_down.weight, target.recurrent_v_down.weight)
    up_weights = (target.recurrent_k_up.weight, target.recurrent_v_up.weight)
    initial_down = tuple(weight.clone() for weight in down_weights)
    mixed_target = surgeon.step0_load_architecture(_gqa().to(torch.bfloat16)).target
    assert mixed_target.k_proj.weight.dtype == torch.bfloat16
    for name in ("recurrent_k_down", "recurrent_k_up", "recurrent_v_down", "recurrent_v_up"):
        assert mixed_target.get_parameter(f"{name}.weight").dtype == torch.float32
    for down, up in zip(down_weights, up_weights, strict=True):
        assert down.shape == (8, 256) and up.shape == (512, 8)
        assert down.count_nonzero() > 0 and up.count_nonzero() == 0
        down.zero_()
        up.fill_(1)
    surgeon.step1_math_init(source, spec, hidden)
    for weight, initial in zip(down_weights, initial_down, strict=True):
        assert torch.equal(weight, initial)
    assert all(weight.count_nonzero() == 0 for weight in up_weights)
    positions = torch.arange(hidden.shape[1])[None].expand(len(hidden), -1)
    for actual, expected in zip(
        rwkv_forward(target, hidden, position_ids=positions),
        rwkv_forward(baseline.target, hidden, position_ids=positions),
        strict=True,
    ):
        assert torch.equal(actual, expected)

    with torch.enable_grad():
        inputs, *_ = target._frontend_inputs(hidden, positions, None)
        gradients = torch.autograd.grad(
            inputs[2].square().mean() + inputs[3].square().mean(), up_weights + down_weights,
        )
    assert all(gradient.count_nonzero() > 0 for gradient in gradients[:2])
    assert all(gradient.count_nonzero() == 0 for gradient in gradients[2:])

    for weight in up_weights:
        weight.normal_(std=0.25)
    inputs, _, _, q, local_key, *_ = target._frontend_inputs(hidden, positions, None)
    key = target.k_norm(target.k_proj(hidden).unflatten(-1, (1, 256)))
    key_increment = target.recurrent_k_up(
        F.silu(target.recurrent_k_down(key.flatten(-2))),
    ).unflatten(-1, (2, 256))
    _, expected = apply_rotary_pos_emb(
        q, key.repeat_interleave(2, dim=-2) + key_increment,
        *target.rotary(hidden, positions), unsqueeze_dim=2,
    )
    assert torch.equal(inputs[2], expected.flatten(-2))
    assert torch.equal(local_key, baseline.target._frontend_inputs(hidden, positions, None)[4])
    value = target.v_proj(hidden)
    expected_value = value.repeat(1, 1, 2) + target.recurrent_v_up(
        F.silu(target.recurrent_v_down(value)),
    )
    assert torch.equal(target._expand_value(value), expected_value)

    shifted_inputs, _, _, shifted_q, *_ = target._frontend_inputs(hidden, positions + 17, None)
    torch.testing.assert_close(
        torch.einsum("bthd,bshd->bhts", shifted_q, shifted_inputs[2].unflatten(-1, (2, 256))),
        torch.einsum("bthd,bshd->bhts", q, expected),
        atol=1e-4, rtol=1e-5,
    )
    prepared = prepare_wkv(target, hidden, None)
    baseline_prepared = prepare_wkv(baseline.target, hidden, None)
    for index in (2, 3):
        assert not torch.equal(prepared[index], baseline_prepared[index])


@pytest.mark.parametrize("head_size", [128, 256])
@torch.no_grad()
def test_gqa_value_split_exact_gate_and_recall(head_size):
    source = _gqa()
    hidden = torch.randn(2, 8, 32)
    config = None
    if head_size == 128:
        config = RwkvConfig(
            hidden_size=32, tmix_hidden_size=512, head_size=128, gate_low_rank_dim=512
        )
    surgeon = GQA2RWKVSurgeon(target_config=config)
    spec = surgeon.step0_load_architecture(source)
    state = surgeon.step1_math_init(source, spec, hidden)
    target = spec.target
    assert target.head_size == head_size
    assert not state.reports[0].metrics["E3_bilinear_svd_adopted"]
    assert target.r_proj.weight.reshape(2, 256, 32)[:, 128:].count_nonzero() > 0
    assert (target.w0 == -12).all() and (target.a0 == -4).all()
    assert target.w2.count_nonzero() == target.a2.count_nonzero() == 0
    torch.testing.assert_close(state.module(hidden)[0], exact_gqa_attention(source, hidden))
    expected_values = source.v_proj(hidden).repeat(1, 1, 2)
    torch.testing.assert_close(target.v_proj(hidden), expected_values)
    source_gate = source.q_proj(hidden).reshape(2, 8, 2, 512)[..., 256:].flatten(-2).sigmoid()
    torch.testing.assert_close((hidden @ target.g1).sigmoid() @ target.g2, source_gate)
    target.o_proj.weight.mul_(1.1)
    state.module.set_lambdas(0.000001)
    torch.testing.assert_close(
        state.module(hidden)[0], exact_gqa_attention(source, hidden), atol=1e-5, rtol=1e-4
    )
    state.module.set_lambdas(0.5)
    assert state.module(hidden)[0].isfinite().all()
    state.module.set_lambdas(0.999999)
    torch.testing.assert_close(
        state.module(hidden)[0], rwkv_reference(target, hidden)[0], atol=1e-5, rtol=1e-4
    )
    state.module.set_lambdas()
    torch.testing.assert_close(state.module(hidden)[0], rwkv_reference(target, hidden)[0])
    assert evaluate_gqa_recall(target, (8,))["teacher_recall_8_hit_at_1"] == 1
    assert "E3_linear_q_nmse" in surgeon.run(source, hidden, mode="audit")[1].reports[0].metrics


def test_gqa_decay_and_erase_gradients_are_live():
    torch.manual_seed(19)
    source = _gqa()
    hidden = torch.randn(2, 8, 32)
    surgeon = GQA2RWKVSurgeon()
    spec = surgeon.step0_load_architecture(source)
    surgeon.step1_math_init(source, spec, hidden)
    target = spec.target
    loss = rwkv_reference(target, hidden)[0].square().mean()
    gradients = torch.autograd.grad(loss, (target.w0, target.w2, target.a0, target.a2))
    assert all(gradient.isfinite().all() and gradient.abs().max() > 0 for gradient in gradients)


def test_gqa_prefix_write_probability_matches_exact_prefix_ratios():
    length = 8
    positions = torch.arange(length)
    distance = positions[:, None] - positions[None, :]
    for retention in (1.0, 0.8):
        scores = (distance.double() * math.log(retention)).masked_fill(distance < 0, -torch.inf)
        probability = scores.softmax(-1)
        expected = retention ** distance.clamp(min=0).double()
        expected = 1.0 / expected.tril().sum(-1)
        torch.testing.assert_close(_prefix_write_probability(probability), expected)
    sink = torch.zeros(length, length, dtype=torch.float64)
    sink[:, 3] = 4
    write = _prefix_write_probability(sink.masked_fill(distance < 0, -torch.inf).softmax(-1))
    assert write[3] > 0.9 and write[4] < 0.02


@pytest.mark.parametrize("gate_rank", [128, 256])
@torch.no_grad()
def test_widened_gqa_dynamic_controls_and_readout(gate_rank, monkeypatch):
    torch.manual_seed(31)
    source = Qwen3_5Attention(
        Qwen3_5TextConfig(
            hidden_size=32, num_hidden_layers=1, layer_types=["full_attention"],
            num_attention_heads=1, num_key_value_heads=1, head_dim=128,
        ),
        0,
    ).eval()
    # A fixed query and rising key scores make recent values dominate each prefix.
    hidden = torch.randn(22, 16, 32)
    hidden[..., 0] = 1
    hidden[..., 1] = torch.linspace(0.05, 1.0, hidden.shape[1])
    source.q_proj.weight[:128].zero_()
    source.q_proj.weight[127, 0] = 1
    source.k_proj.weight.zero_()
    source.k_proj.weight[126, 0] = 1
    source.k_proj.weight[127, 1] = 1
    source.v_proj.weight[:, :2].zero_()
    config = RwkvConfig(
        hidden_size=32, tmix_hidden_size=256, head_size=128, gate_low_rank_dim=gate_rank,
        decay_low_rank_dim=8, a_low_rank_dim=8, decay_scale=8.0,
    )
    calibration = hidden[:11]
    surgeon = GQA2RWKVSurgeon(target_config=config)
    state = surgeon.step1_math_init(source, surgeon.step0_load_architecture(source), calibration)
    target = state.module.canonical
    init = state.reports[0].metrics
    assert init["E4_11823_adopted"]
    assert init["E3_complementary_basis_adopted"]
    assert init["E4_affine_nmse"] == pytest.approx(init["E4_static_affine_nmse"])
    torch.testing.assert_close(target.o_proj.weight[:, :128], source.o_proj.weight)
    assert target.o_proj.weight[:, 128:].count_nonzero() == 0
    assert target.g1[:, 128:].count_nonzero() == target.g2[128:].count_nonzero() == 0
    assert all(getattr(target, name).count_nonzero() for name in ("w1", "w2", "a1", "a2"))
    assert not torch.equal(target.w0.flatten()[:128], target.w0.flatten()[128:])
    parts = prepare_wkv(target, hidden, None)
    logits, erase = parts[1], parts[5]
    assert (logits[:, 1:] - logits[:, :-1]).abs().max() > 0
    assert (erase.norm(dim=-1)[:, 1:] - erase.norm(dim=-1)[:, :-1]).abs().max() > 0
    source_gate = source.q_proj(hidden)[..., 128:].sigmoid()
    torch.testing.assert_close(parts[-2], source_gate.repeat(1, 1, 2))
    teacher = exact_gqa_attention(source, hidden)
    torch.testing.assert_close(state.module(hidden)[0], teacher)
    state.module.set_lambdas(0.5)
    assert state.module(hidden)[0].isfinite().all()
    state.module.set_lambdas(1.0)
    torch.testing.assert_close(state.module(hidden)[0], rwkv_reference(target, hidden)[0])
    before = (state.module(hidden)[0] - teacher).square().mean()
    final = surgeon.step3_absorb_error(state, source, hidden)
    assert final.module.o_proj.weight.shape == (32, 256)
    readout_metrics = final.reports[-1].metrics
    assert readout_metrics["projected_nmse_after"] < readout_metrics["projected_nmse_before_output"]
    assert readout_metrics["projected_output_input_width"] == 256
    assert (rwkv_reference(final.module, hidden)[0] - teacher).square().mean() < before
    assert surgeon.step5_collect_metrics(source, final.module, hidden).metrics["tmix_nmse"] < 1

    original = target.o_proj.weight.clone()

    tried_ridges = []

    def unstable_solve(gram, cross, *, ridge_factor):
        tried_ridges.append(ridge_factor)
        return cross.T.new_full((cross.shape[-1], gram.shape[-1]), float("nan"))

    monkeypatch.setattr("any2rwkv.tmix.base.solve_normal_equations", unstable_solve)
    rejected = surgeon.step3_absorb_error(state, source, hidden)
    assert not rejected.reports[-1].metrics["projected_output_adopted"]
    assert tried_ridges == [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
    torch.testing.assert_close(target.o_proj.weight, original, atol=0, rtol=0)

    rejecting = GQA2RWKVSurgeon(target_config=config, min_recall=0.9)

    def evaluate(target, *, use_flash, bank_width):
        assert bank_width == source.o_proj.in_features < target.tmix_hidden_size
        return {"recall_1024_hit_at_1": 0.9375, "bank_0_recall_1024_hit_at_1": 0.875}

    monkeypatch.setattr("any2rwkv.tmix.gqa2rwkv.evaluate_gqa_recall", evaluate)
    fallback = rejecting.step1_math_init(
        source, rejecting.step0_load_architecture(source), calibration,
    )
    assert not fallback.reports[0].metrics["E4_11823_adopted"]
    assert (fallback.module.canonical.w0 == -12).all()


@torch.no_grad()
def test_gqa_static_bias_damping_preserves_fast_bank(monkeypatch):
    torch.manual_seed(37)
    source = _gqa()
    channels = source.o_proj.in_features
    hidden = torch.randn(2, 8, 32)
    hidden[..., 0] = 1
    source.v_proj.weight.zero_()
    source.v_proj.weight[0, 0] = 4
    config = RwkvConfig(
        hidden_size=32, tmix_hidden_size=2 * channels, head_size=256, gate_low_rank_dim=channels,
    )

    def evaluate(target, *, use_flash, bank_width):
        hit = float(target.g_norm.bias[0].abs() <= 1.1)
        return {"bank_0_recall_1024_hit_at_1": hit}

    monkeypatch.setattr("any2rwkv.tmix.gqa2rwkv.evaluate_gqa_recall", evaluate)
    surgeon = GQA2RWKVSurgeon(target_config=config, min_recall=0.9, dynamic_init=False)
    spec = surgeon.step0_load_architecture(source)
    surgeon.step1_math_init(source, spec, hidden)

    bank_0, bank_1 = spec.target.g_norm.bias.split(channels)
    expected = source.v_proj.weight[:, 0].repeat(2)
    assert surgeon._accept_recall(spec.target)
    torch.testing.assert_close(bank_0, expected * 0.25)
    torch.testing.assert_close(bank_1, expected)


@torch.no_grad()
def test_gqa_step3_recovers_pre_projection_shortcut(monkeypatch):
    torch.manual_seed(48)
    source = _gqa()
    hidden = torch.randn(12, 64, 32)
    surgeon = GQA2RWKVSurgeon()
    spec = surgeon.step0_load_architecture(source)
    state = surgeon.step1_math_init(source, spec, hidden[:2])
    target = spec.target
    expected_shortcut = torch.randn_like(target.r_k) * 0.2

    def teacher_features(source, hidden, rotary):
        raw, inputs = wkv_features(target, hidden)
        current = target.r_k.clone()
        target.r_k.copy_(expected_shortcut)
        _, features = readout(target, raw, *inputs)
        target.r_k.copy_(current)
        return features

    monkeypatch.setattr("any2rwkv.tmix.gqa2rwkv._exact_features", teacher_features)
    final = surgeon.step3_absorb_error(state, source, hidden, batch_size=3)
    metrics = final.reports[-1].metrics
    assert metrics["r_k_validation_nmse"] < metrics["g_norm_validation_nmse"]
    assert metrics["pre_projection_after_nmse"] < metrics["pre_projection_before_nmse"]
    assert target.r_k.count_nonzero() > 0
    assert target.o_proj.weight.isfinite().all()


@pytest.mark.parametrize("finite_refit", [True, False])
def test_absorb_output_residual_selects_normalized_ridge_and_refits(monkeypatch, finite_refit):
    target = nn.Module()
    target.o_proj = nn.Linear(1, 2, bias=False)
    nn.init.zeros_(target.o_proj.weight)
    hidden = torch.ones(4, 1, 1)
    expected = torch.tensor([[[1000., 1.]], [[1000., 1.]], [[700., 1.]], [[700., 1.]]])
    forward_batches = []

    def features(target, inputs, first):
        forward_batches.append(len(inputs))
        return inputs, ()

    def solve(gram, cross, *, ridge_factor):
        if gram.item() == len(hidden) and not finite_refit:
            return torch.full_like(cross.T, torch.nan)
        return solve_normal_equations(gram, cross, ridge_factor=ridge_factor)

    monkeypatch.setattr("any2rwkv.tmix.base.wkv_features", features)
    monkeypatch.setattr("any2rwkv.tmix.base.readout", lambda target, raw: (target.o_proj(raw), raw))
    monkeypatch.setattr("any2rwkv.tmix.base.solve_normal_equations", solve)
    metrics = absorb_output_residual(target, hidden, expected, validation_split=2, batch_size=1)

    assert forward_batches == [1, 1, 1, 1]
    assert metrics["projected_output_ridge_factor"] == 0.1
    large_channel = 850. if finite_refit else 1000.
    torch.testing.assert_close(target.o_proj.weight, torch.tensor([[large_channel], [1.]]) / 1.1)


def test_gqa_acceptance_gates_retrieval_bank_and_checks_all_metrics():
    recall = {"recall_1024_hit_at_1": 0.5}
    with pytest.raises(ValueError, match="recall_1024_hit_at_1"):
        require_gqa_acceptance(recall)

    bank_0 = "bank_0_recall_1024_hit_at_1"
    bank_1 = "bank_1_recall_1024_hit_at_1"
    flash = "flash_reference_1024_nmse"
    metrics = recall | {bank_0: 1.0, bank_1: 0.0, flash: 1e-3}
    require_gqa_acceptance(metrics)
    for name, value in ((bank_0, 0.8), (bank_1, math.nan), (flash, 2e-3)):
        with pytest.raises(ValueError, match=name):
            require_gqa_acceptance(metrics | {name: value})


@torch.no_grad()
def test_recall_probe_distinguishes_retrieval_from_a_collapsed_key():
    target = RwkvAttention(RwkvConfig(hidden_size=128, head_size=128), 0)
    initialize_controls(target)
    target.r_proj.weight.copy_(torch.eye(128))
    target.k_proj.weight.copy_(torch.eye(128))
    assert evaluate_gqa_recall(target, (16,))["recall_16_hit_at_1"] == 1
    target.k_proj.weight.zero_()
    result = evaluate_gqa_recall(target, (16,))
    assert result["recall_16_hit_at_1"] == 0
    assert result["teacher_recall_16_hit_at_1"] == 1


@torch.no_grad()
def test_recall_probe_uses_far_query_and_write_gate():
    target = HybridSwaRwkvAttention(
        RwkvConfig(hidden_size=64, head_size=64), 0,
        recurrent_q_rank=8, recurrent_write_gate=True, recurrent_shortcut=False,
    )
    initialize_controls(target)
    target.r_proj.weight.copy_(torch.eye(64))
    target.k_proj.weight.copy_(torch.eye(64))
    assert evaluate_gqa_recall(target, (16,))["recall_16_hit_at_1"] == 1
    target.recurrent_write_gate.bias.fill_(-100)
    assert evaluate_gqa_recall(target, (16,))["recall_16_hit_at_1"] == 0
    target.recurrent_write_gate.bias.zero_()
    # Reverse the read direction for the probe's head-zero code.
    target.recurrent_q_down[0, 3, 0] = 1
    target.recurrent_q_up[0, 0, 3] = -3
    assert evaluate_gqa_recall(target, (16,))["recall_16_hit_at_1"] == 0


def test_sparse_to_dense_to_rwkv():
    class Sparse(DenseGQA):
        def forward(self, hidden):
            return exact_gqa_attention(self, hidden) * 0.9

    source = Sparse(_gqa())
    _, result = QSA2RWKVSurgeon().run(source, torch.randn(2, 5, 32), mode="init_only", strict=True)
    assert len(result.hops) == 2
    assert result.hops[0].progress["final"].is_complete
    assert "tmix_nmse" in result.hops[1].reports[-1].metrics


def test_mla_latent_absorption_and_unaligned_contract():
    source = nn.Module()
    source.kv_a_proj_with_mqa = nn.Linear(32, 20, bias=False)
    source.w_uk = nn.Linear(16, 128, bias=False)
    source.w_uv = nn.Linear(16, 128, bias=False)
    source.q_proj = nn.Linear(32, 128, bias=False)
    source.o_proj = nn.Linear(128, 32, bias=False)
    config = RwkvConfig(hidden_size=32, tmix_hidden_size=128, head_size=128)
    with pytest.warns(SurgeryIncompleteWarning, match="a0"):
        target, result = MLA2RWKVSurgeon(config).run(source)
    torch.testing.assert_close(
        target.k_proj.weight, source.w_uk.weight @ source.kv_a_proj_with_mqa.weight[:16]
    )
    assert set(result.progress["final"].resolved) == {f"{name}_proj.weight" for name in "rkvo"}


def test_kda_diagonal_delta_update_and_unaligned_contract():
    q, k, v = torch.randn(3, 8)
    beta, log_decay = torch.rand(1), -torch.rand(8)
    memory = torch.randn(8, 8)
    decayed = memory * log_decay.exp()[:, None]
    expected = decayed + k[:, None] * beta * (v - k @ decayed)[None]
    _, write, value, left, right, decay = kda_to_dplr(q, k, v, beta, log_decay)
    actual = memory * decay.exp()[:, None] + right[:, None] * (left @ memory)[None]
    torch.testing.assert_close(actual + write[:, None] * value[None], expected)
    source = nn.Module()
    for name in "qkv":
        setattr(source, f"{name}_proj", nn.Linear(32, 128, bias=False))
    source.o_proj = nn.Linear(128, 32, bias=False)
    config = RwkvConfig(hidden_size=32, tmix_hidden_size=128, head_size=128)
    with pytest.warns(SurgeryIncompleteWarning, match="w0"):
        _, result = KDA2RWKVSurgeon(config).run(source)
    assert "k_proj.weight" in result.progress["final"].resolved
