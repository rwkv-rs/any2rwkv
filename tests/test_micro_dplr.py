"""Unit tests for MicroHeadDPLR, Lean P0 numerical invariants, and LESSPositiveState."""

import ast
from pathlib import Path
from unittest.mock import patch

import pytest
import tilelang
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from any2rwkv.tmix import (
    LESSPositiveState,
    MicroHeadDPLR,
    base,
    chunk_dplr_parallel_reads,
    chunk_dplr_scan,
    micro_dplr,
    sequential_dplr_scan,
)
from paper.experiments.grouped import GroupedState
from paper.experiments.micro_eval import boundary_blend, exact_swa_full, window_targets


def test_value_partition_equivalence_p0_1():
    """Verify Lean P0-1: 4x64x64 MicroHeadDPLR matches 1x64x256 GroupedState to FP64 precision."""
    torch.manual_seed(7)
    src = GroupedState(groups=2, heads=8, width=256, rank=64, erase=True).eval()
    micro = MicroHeadDPLR.from_grouped_state(
        src, mode="shared_scalar", indep_qk_rank=0, dynamic_gate=False,
    ).eval()

    g_dim, heads, length, width, chunk = 2, 8, 128, 256, 32
    key = torch.randn(g_dim, length, width, dtype=torch.float64)
    val = torch.randn(g_dim, length, width, dtype=torch.float64)
    query = torch.randn(length // chunk, heads, width, dtype=torch.float64)

    with torch.no_grad():
        u0 = F.normalize(key @ src.key.double() + src.offset.double(), dim=-1)
        r_ctrl, d_ctrl = (key @ src.control.double() + src.initial.double()).unbind(-1)
        beta0 = r_ctrl.sigmoid().unsqueeze(-1)
        lw0 = -F.softplus(d_ctrl.clamp(-14.0, -3.0)).unsqueeze(-1)
        q0 = (
            F.normalize(query.transpose(0, 1) @ src.query.double() + src.read_bias.double(), dim=-1)
            * src.scale.double()[:, None, None]
        )
        q0 = q0.unflatten(0, (g_dim, -1)).transpose(1, 2)

        state = torch.zeros(g_dim, 64, width, dtype=torch.float64)
        ref_reads = []
        for t in range(length):
            mem = lw0[:, t].exp().unsqueeze(-1) * state
            err = val[:, t] - (u0[:, t].unsqueeze(1) @ mem).squeeze(1)
            state = mem + (u0[:, t] * beta0[:, t]).unsqueeze(-1) * err.unsqueeze(1)
            if (t + 1) % chunk == 0:
                ref_reads.append((q0[:, (t + 1) // chunk - 1] @ state).flatten(0, 1))
        ref_reads = torch.stack(ref_reads, dim=0)

        u, eta, log_w, delta = micro.writes(key, dtype=torch.float64)
        v_blocks = val.unflatten(-1, (4, 64)).transpose(1, 2).flatten(0, 1)
        states = chunk_dplr_scan(
            u, v_blocks, eta, log_w, delta, chunk=chunk,
        ).unflatten(0, (g_dim, 4))
        r = micro.reads(query, dtype=torch.float64)
        micro_reads = (r @ states).permute(2, 0, 3, 1, 4).flatten(1, 2).flatten(2)

    assert (ref_reads - micro_reads).abs().max().item() < 1e-12


def test_ortho_dplr_chunk_parallel_and_energy_p0_4():
    """Verify Lean P0-4 orthogonality, exact overwrite, energy bound, and scan equivalence."""
    torch.manual_seed(11)
    net = MicroHeadDPLR(mode="ortho_dplr", indep_qk_rank=8, dynamic_gate=True).eval()
    with torch.no_grad():
        net.w_up.normal_(0, 0.3)
        net.d_up.normal_(0, 0.5)
        net.k_up.normal_(0, 0.1)
        net.q_up.normal_(0, 0.1)

    g_dim, heads, length, width, chunk = 2, 8, 96, 256, 32
    key = torch.randn(g_dim, length, width, dtype=torch.float64)
    val = torch.randn(g_dim, length, width, dtype=torch.float64)
    query = torch.randn(length, heads, width, dtype=torch.float64)

    with torch.no_grad():
        u, eta, log_w, delta = net.writes(key, dtype=torch.float64)
        assert delta is not None
        assert (u * delta).sum(-1).abs().max().item() < 1e-12

        v_blocks = val.unflatten(-1, (4, 64)).transpose(1, 2).flatten(0, 1)
        st_chunk = chunk_dplr_scan(u, v_blocks, eta, log_w, delta, chunk=chunk)
        st_seq, _, _ = sequential_dplr_scan(
            u, v_blocks, eta, log_w, delta, chunk=chunk, state_dtype=torch.float64,
        )
        assert (st_chunk - st_seq).abs().max().item() < 1e-12

        # Verify causal per-token parallel readout matches token-by-token sequential
        r = net.reads(query, dtype=torch.float64).flatten(0, 1)
        par_out, par_st = chunk_dplr_parallel_reads(
            u, v_blocks, eta, log_w, r, delta, chunk=chunk, s_batch=2,
        )
        all_st, seq_st, _ = sequential_dplr_scan(
            u, v_blocks, eta, log_w, delta, chunk=1, state_dtype=torch.float64,
        )
        seq_out = torch.einsum("htqd,htdv->htqv", r, all_st)
        assert (par_out - seq_out).abs().max().item() < 1e-12
        assert (par_st - seq_st).abs().max().item() < 1e-12

        # Verify step-by-step Lean P0-4 energy inequality ||S'||_F^2 <= ||S||_F^2 + eta ||v||^2
        prev = torch.zeros(8, 64, 64, dtype=torch.float64)
        for t in range(length):
            nxt = all_st[:, t]
            lhs = nxt.square().sum(dim=(-2, -1))
            rhs = (
                prev.square().sum(dim=(-2, -1)) + eta[:, t, 0] * v_blocks[:, t].square().sum(dim=-1)
            )
            assert (lhs <= rhs + 1e-10).all()
            prev = nxt


def test_byte_budgets_and_less_consistency():
    """Verify exact 64 KiB persistent state budgets and LESS parallel/sequential equivalence."""
    torch.manual_seed(13)
    micro = MicroHeadDPLR(mode="ortho_dplr").eval()
    less = LESSPositiveState(groups=2, heads=8, width=256, rank=62).eval()

    g_dim, heads, length, width = 2, 8, 96, 256
    key = torch.randn(g_dim, length, width)
    val = torch.randn(g_dim, length, width)
    query = torch.randn(length, heads, width)
    logz = torch.randn(length, heads)
    local = torch.randn(length, heads, width)

    with torch.no_grad():
        _, micro_st = micro.sequential_blend(
            key, val, query, logz, local, state_dtype=torch.float16,
        )
        assert micro_st.untyped_storage().nbytes() == 65536

        par_l, (h_par, z_par) = less.parallel_blend(key, val, query, logz, local)
        seq_l, (h_seq, z_seq) = less.sequential_blend(
            key, val, query, logz, local, state_dtype=torch.float32,
        )
        assert less.persistent_bytes(torch.float16) == 63984 <= 65536
        assert (par_l - seq_l).abs().max().item() < 1e-4
        assert (h_par.float() - h_seq).abs().max().item() < 5e-2
        assert (z_par - z_seq).abs().max().item() < 1e-4


def test_slowest_channel_bounds_orthogonal_erase():
    net = MicroHeadDPLR(groups=1, heads=2, width=8, blocks=2, rank=4)
    with torch.no_grad():
        net.initial[..., 1].fill_(-14)
        net.d_bias[..., 1].fill_(1000)
        u, eta, log_w, delta = net.writes(torch.zeros(1, 1, 8), dtype=torch.float64)
    g2 = log_w.exp().amax(dim=-1).square()
    bound = (1 - g2) * (1 - g2 * (1 - eta[..., 0]))
    assert (g2 * delta.square().sum(-1) <= bound).all()
    torch.testing.assert_close((u * delta).sum(-1), torch.zeros_like(g2))


def test_causal_blend_short_chunks_and_capped_router():
    torch.manual_seed(32)
    k, v = torch.randn(2, 2, 67, 8)
    q, local = torch.randn(2, 67, 4, 8)
    logz = torch.randn(67, 4)
    micro = MicroHeadDPLR(groups=2, heads=4, width=8, blocks=2, rank=4)
    positive = LESSPositiveState(groups=2, heads=4, width=8, rank=4)
    with torch.no_grad():
        micro.ratio.normal_(0, 0.1)
        micro.rel_w.normal_(0, 0.1)
        micro.d_up.normal_(0, 0.1)
    for net in (micro, positive):
        full, _ = net.parallel_blend(k, v, q, logz, local, clamp_counts=17)
        ref, _ = net.sequential_blend(k, v, q, logz, local, state_dtype=torch.float32,
                                      clamp_counts=17)
        torch.testing.assert_close(full, ref, rtol=1e-5, atol=2e-6)
        idx = torch.tensor([31, 63])
        case = dict(key=k, value=v, query=q[idx], local=local[idx], logz=logz[idx], q_ev_idx=idx)
        boundary = boundary_blend(net, case)
        raw, _ = net.parallel_blend(k, v, q, logz, local)
        torch.testing.assert_close(boundary, raw[idx], rtol=1e-5, atol=2e-6)
        boundary.square().mean().backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
    u, eta, lw, delta = micro.writes(k[:, :7])
    vb = v[:, :7].unflatten(-1, (2, 4)).transpose(1, 2).flatten(0, 1)
    states = chunk_dplr_scan(u, vb, eta, lw, delta, chunk=32)
    seq, last, _ = sequential_dplr_scan(u, vb, eta, lw, delta, chunk=32, state_dtype=torch.float32)
    assert seq.shape == states.shape == (4, 0, 4, 4)
    _, final = micro.parallel_blend(k[:, :7], v[:, :7], q[:7], logz[:7], local[:7])
    torch.testing.assert_close(final, last, rtol=1e-5, atol=2e-6)


@pytest.mark.parametrize("module", [base, micro_dplr])
def test_no_direct_triton_import(module):
    tree = ast.parse(Path(module.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(name.name.split(".")[0] != "triton" for name in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] != "triton"


def test_tilelang_cuda_lowering():
    # Exercise the dynamic signatures and fragment layouts even without a driver.
    target = tilelang.tvm.target.Target({"kind": "cuda", "arch": "sm_120"})
    with target:
        for fn, args in [
            (base._accumulate_window, (1024, 4)),
            (base._eviction_trace, (2, 1024, 415, 64)),
            (micro_dplr._recurrent_kernel, (2, 4, 4, 64, 64, "bfloat16", "float16",
                                           None, False, "raw")),
            (micro_dplr._recurrent_kernel, (2, 2, 4, 256, 128, "float32", "bfloat16",
                                           "bfloat16", True, "neff_eta")),
            (micro_dplr._recurrent_kernel, (2, 4, 4, 64, 64, "bfloat16", "float16",
                                           "float16", True, "raw", True)),
            (micro_dplr._recurrent_kernel, (2, 4, 4, 64, 64, "bfloat16", "float16",
                                           "float16", True, "neff_unit", True)),
        ]:
            assert tilelang.lower(fn.get_tir(*args), target=target).kernel_source


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("rank,dv,mode,dtype,count_mode", [
    (64, 64, "ortho_dplr", torch.float16, "raw"),
    (128, 32, "kda", torch.bfloat16, "neff_unit"),
    (256, 128, "ortho_dplr", torch.float32, "neff_eta"),
    (64, 32, "kda", torch.float16, "neff_unit_groupmean"),
])
@torch.no_grad()
def test_batched_continuation(device, rank, dv, mode, dtype, count_mode):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(172)
    batch, groups, heads, blocks = 4, 2, 4, 2
    width = dv * blocks
    net = MicroHeadDPLR(groups, heads, width, blocks, rank, mode, indep_qk_rank=0).to(device)
    net.w_bias.normal_(0, 0.3)
    if mode == "ortho_dplr":
        net.d_bias.normal_()
    k, v = torch.randn(2, batch, groups, 9, width, device=device, dtype=torch.bfloat16)
    q = torch.randn(batch, 9, heads, width, device=device)
    state = torch.randn(batch, groups * blocks, rank, dv, dtype=dtype, device=device) * 0.05
    count = (torch.arange(batch, device=device) if count_mode == "raw"
             else torch.rand(batch, groups, blocks, device=device))
    opts = dict(state_dtype=dtype, count_mode=count_mode)
    ref = net.sequential_reads(k, v, q, initial_state=state, initial_count=count,
                               use_kernel=False, **opts)
    for i in range(batch):
        single = net.sequential_reads(k[i], v[i], q[i], initial_state=state[i],
                                      initial_count=count[i], use_triton=False, **opts)
        for expected, actual in zip(ref, single, strict=True):
            torch.testing.assert_close(actual, expected[i], rtol=0, atol=0)
    parts, counts = [], []
    with patch.object(micro_dplr, "_recurrent_kernel",
                      wraps=micro_dplr._recurrent_kernel) as launch:
        for lo, hi in ((0, 5), (5, 6), (6, 9)):
            part, state, n = net.sequential_reads(
                k[:, :, lo:hi], v[:, :, lo:hi], q[:, lo:hi], initial_state=state,
                initial_count=count, use_kernel=True, **opts,
            )
            count = n[:, -1]
            counts.append(n)
            parts.append(part)
        assert launch.call_count == (3 if device == "cuda" else 0)
    torch.testing.assert_close(torch.cat(parts, 1), ref[0], rtol=0, atol=0)
    torch.testing.assert_close(state, ref[1], rtol=0, atol=0)
    torch.testing.assert_close(torch.cat(counts, 1), ref[2], rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["dir_dplr", "ortho_dplr"])
@pytest.mark.parametrize("count_mode", ["raw", "neff_eta", "neff_unit", "neff_unit_groupmean"])
@torch.no_grad()
def test_masked_batched_writes(mode, count_mode):
    """Skipped writes preserve nonzero carry, even across a wholly padded slab."""
    torch.manual_seed(304)
    net = MicroHeadDPLR(2, 4, 16, 2, 8, mode)
    net.d_bias.normal_()
    net.w_bias.normal_()
    key, value = torch.randn(2, 4, 2, 7, 16)
    query = torch.randn(4, 7, 4, 16)
    state = torch.randn(4, 4, 8, 8, dtype=torch.float16)
    count = torch.arange(4) + 3 if count_mode == "raw" else torch.rand(4, 2, 2)
    valid = torch.tensor([[0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 1, 1, 1],
                          [1, 0, 1, 1, 0, 1, 0], [1, 1, 1, 1, 1, 1, 1]], dtype=torch.bool)
    reads, final, counts = net.sequential_reads(
        key, value, query, valid=valid, count_mode=count_mode,
        initial_state=state, initial_count=count,
    )
    for i, keep in enumerate(valid):
        if not keep.any():
            assert torch.equal(final[i], state[i])
            assert torch.equal(counts[i], count[i].expand_as(counts[i]))
            continue
        ref, last, expected = net.sequential_reads(
            key[i, :, keep], value[i, :, keep], query[i, keep], count_mode=count_mode,
            initial_state=state[i], initial_count=count[i],
        )
        torch.testing.assert_close(reads[i, keep], ref, rtol=0, atol=0)
        torch.testing.assert_close(final[i], last, rtol=0, atol=0)
        history = torch.cat((count[i:i + 1], expected))
        torch.testing.assert_close(counts[i], history[keep.cumsum(0)], rtol=0, atol=0)


requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
)


@requires_cuda
@pytest.mark.parametrize("groups,heads", [(2, 8), (4, 24)])
@pytest.mark.parametrize("mode", ["ortho_dplr", "kda"])
@pytest.mark.parametrize("state_dtype,count_mode,length", [
    (torch.float16, "raw", 67),
    (torch.bfloat16, "neff_unit", 67),
    (torch.float32, "neff_eta", 512),
    (torch.float16, "neff_unit_groupmean", 7),
])
@torch.no_grad()
def test_tilelang_sequential_blend(groups, heads, mode, state_dtype, count_mode, length):
    torch.manual_seed(42)
    net = MicroHeadDPLR(groups=groups, heads=heads, mode=mode).cuda()
    net.w_up.normal_(0, 0.3)
    net.k_up.normal_(0, 0.1)
    net.q_up.normal_(0, 0.1)
    if mode == "ortho_dplr":
        net.d_up.normal_(0, 0.5)
    # Make the gate sensitive to both effective counts and readout errors.
    net.ratio[:, -2].fill_(0.25)
    net.rel_w.normal_(0, 0.05)
    key, value = torch.randn(2, length, groups, 512, device="cuda").transpose(1, 2)[..., ::2]
    query, local = torch.randn(2, heads, length, 256, device="cuda").transpose(1, 2)
    logz = torch.randn(heads, length, device="cuda").T
    args = key, value, query, logz, local
    opts = dict(state_dtype=state_dtype, count_mode=count_mode, clamp_counts=17, gate_scale=0.8)
    with patch.object(micro_dplr, "_recurrent_kernel",
                      wraps=micro_dplr._recurrent_kernel) as launch:
        ref, ref_state = net.sequential_blend(*args, **opts, use_triton=False)
        launch.assert_not_called()
        out, state = net.sequential_blend(*args, **opts, use_triton=True)
        launch.assert_called_once()
    torch.testing.assert_close(out, ref, atol=0, rtol=0)
    torch.testing.assert_close(state, ref_state, atol=0, rtol=0)


@requires_cuda
@pytest.mark.parametrize("length,dtype", [
    (0, torch.float16), (1, torch.float16), (7, torch.bfloat16), (4096, torch.float16),
])
def test_tilelang_rounded_reads_and_writeback_observer(length, dtype):
    from paper.experiments.run_2b_fp16_suite import Writebacks

    torch.manual_seed(7)
    net = MicroHeadDPLR(groups=1, heads=2, width=64, blocks=2, dynamic_gate=False).cuda()
    # Zero keys and queries select the first state row exactly. A unit gate
    # exposes every rounded write with no readout reduction error.
    k = torch.zeros(1, length, 64, device="cuda")
    q = torch.zeros(length, 2, 64, device="cuda")
    args = k, torch.randn_like(k), q, q[..., 0], q
    out, state = net.sequential_blend(*args, state_dtype=dtype, gate_scale=2.0)
    observer = Writebacks(dtype, check_less=False)
    with observer.capture():
        ref, ref_state = net.sequential_blend(*args, state_dtype=dtype, gate_scale=2.0)
    if length:
        observer.summarize(ref_state, length, 0, {})
    torch.testing.assert_close(out, ref, atol=0, rtol=0)
    torch.testing.assert_close(state, ref_state, atol=0, rtol=0)


def test_chronological_targets_recover_dense_attention():
    torch.manual_seed(5)
    q = torch.randn(1, 17, 4, 8)
    k, v = torch.randn(2, 1, 17, 2, 8)
    idx = torch.arange(6, 17)
    y, z = exact_swa_full(q, k, v, window=4, sinks=2, block=3)
    local, logz, mass, far = window_targets(q, k, v, idx, window=4, sinks=2)
    torch.testing.assert_close(local, y[0, idx])
    torch.testing.assert_close(logz, z[0, idx])
    dense = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True, enable_gqa=True,
    )
    expected = dense[0].transpose(0, 1)[idx]
    torch.testing.assert_close(torch.lerp(local, far, mass[..., None]), expected)


def test_legacy_checkpoint_and_decoupled_controls():
    checkpoint = Path(__file__).parents[1] / "paper/evidence/grouped/micro-ortho/3.safetensors"
    legacy = MicroHeadDPLR()
    legacy.load_state_dict(load_file(checkpoint))
    torch.manual_seed(47)
    q, local = torch.randn(2, 7, 8, 256)
    k, v = torch.randn(2, 2, 7, 256)
    z = torch.randn(7, 8)
    args = k, v, q, z, local
    counts = torch.arange(1, 8)
    p = (micro_dplr._mass_features(q, z, counts) * legacy.ratio).sum(-1).sigmoid()
    linear, _ = legacy.parallel_blend(*args, readout_mode="linear")
    reads, _, _ = legacy.sequential_reads(k, v, q, state_dtype=torch.float32)
    torch.testing.assert_close(linear, local + 0.4 * p[..., None] * (reads.flatten(2) - local))

    net = MicroHeadDPLR(decoupled_gate=True)
    with torch.no_grad():
        net.beta_ratio[:, -1].fill_(torch.log(torch.tensor(3.0)))
    blocks = local.unflatten(-1, (4, 64))
    reads, _, _ = net.sequential_reads(k, v, q, state_dtype=torch.float32)
    alpha, beta = net.effective_gates(q, z, counts, reads, blocks)
    torch.testing.assert_close(alpha, torch.full_like(alpha, 0.5))
    torch.testing.assert_close(beta, torch.full_like(beta, 0.75))
    out, _ = net.parallel_blend(*args)
    torch.testing.assert_close(out, 0.5 * local + 0.75 * reads.flatten(2))
    out.square().mean().backward()
    for weight in (net.ratio, net.beta_ratio, net.beta_scale, net.beta_rel_w):
        assert weight.grad.abs().sum() > 0
    control = MicroHeadDPLR(decoupled_gate=True, zero_read=True)
    control.load_state_dict(net.state_dict())
    assert control.effective_gates(q, z, counts, reads, blocks)[1].count_nonzero() == 0
    torch.testing.assert_close(control.sequential_blend(*args)[0], 0.5 * local)
    torch.testing.assert_close(net.parallel_blend(*args, readout_mode="zero_read")[0], 0.5 * local)


def test_count_free_transfer_resets_supervised_gates():
    src = GroupedState(groups=1, heads=2, width=8, rank=4)
    with torch.no_grad():
        src.ratio.fill_(3.0)
        src.gain.fill_(0.25)
    net = MicroHeadDPLR.from_grouped_state(src, blocks=2, count_free=True, decoupled_gate=True)
    torch.testing.assert_close(net.key, src.key)
    for ratio, gain in ((net.ratio, net.gain), (net.beta_ratio, net.beta_scale)):
        assert ratio.count_nonzero() == 0
        torch.testing.assert_close(gain, torch.ones_like(gain))
    legacy = MicroHeadDPLR.from_grouped_state(src, blocks=2)
    torch.testing.assert_close(legacy.ratio, src.ratio)
    torch.testing.assert_close(legacy.gain, src.gain[:, None].expand_as(legacy.gain))


def test_count_free_gradients_and_frozen_interventions():
    torch.manual_seed(21)
    net = MicroHeadDPLR(groups=1, heads=2, width=8, blocks=2, rank=4, count_free=True)
    with torch.no_grad():
        net.ratio.normal_(0, 0.2)
        net.rel_w.normal_(0, 0.5)
    key, value = torch.randn(2, 1, 11, 8)
    q, local = torch.randn(2, 11, 2, 8)
    z = torch.randn(11, 2)
    args = key, value, q, z, local
    blocks = local.unflatten(-1, (2, 4))
    reads, _, counts = net.sequential_reads(key, value, q, state_dtype=torch.float32)
    g = net.effective_gates(q, z, counts, reads, blocks)
    other = net.effective_gates(q, z, counts * 900, reads, blocks)
    torch.testing.assert_close(g, other, atol=0, rtol=0)
    weights = (net.ratio, net.rel_w)
    grads = torch.autograd.grad(g.sum(), weights)
    for a, b in zip(grads, torch.autograd.grad(other.sum(), weights), strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        assert a[..., -2].count_nonzero() == 0
    per_block = torch.rand(11, 1, 2)
    torch.testing.assert_close(g, net.effective_gates(q, z, per_block, reads, blocks))
    donor = torch.randn_like(reads, dtype=torch.float64)
    orthogonal = reads - F.normalize(blocks, dim=-1) * (
        reads * F.normalize(blocks, dim=-1)
    ).sum(-1, keepdim=True)
    for mode, replacement in (
        ("zero", torch.zeros_like(reads)),
        ("permute", F.normalize(donor.float(), dim=-1) * reads.norm(dim=-1, keepdim=True)),
        ("ortho", orthogonal),
    ):
        kwargs = dict(read_intervention=mode, permute_reads=donor, freeze_gate=True)
        expected = (blocks + g[..., None] * (replacement - blocks)).flatten(2)
        full, _ = net.parallel_blend(*args, **kwargs)
        online, _ = net.sequential_blend(*args, **kwargs, state_dtype=torch.float32)
        torch.testing.assert_close(full, expected)
        torch.testing.assert_close(online, expected)
    recomputed = net.parallel_blend(*args, read_intervention="zero", freeze_gate=False)[0]
    assert not torch.allclose(recomputed, (blocks * (1 - g[..., None])).flatten(2))


def test_asymmetric_write_diagnostics():
    key = torch.randn(1, 4, 8)
    net = MicroHeadDPLR(groups=1, heads=2, width=8, blocks=2, rank=4)
    with torch.no_grad():
        net.d_bias.normal_()
        _, eta, log_w, delta = net.writes(key)
    stats = net.write_diagnostics(key, state=torch.tensor([3.0, 4.0]))
    assert stats["gamma_max"] == pytest.approx(log_w.exp().max().item())
    assert stats["eta_mean"] == pytest.approx(eta.mean().item())
    assert stats["delta_norm_mean"] == pytest.approx(delta.norm(dim=-1).mean().item())
    assert 0 < stats["delta_over_eta_mean"] < 1 and 0 < stats["delta_over_dmax_mean"] < 1
    assert stats["state_peak_abs"] == 4 and stats["state_rms"] == pytest.approx(12.5**0.5)
    assert stats["nonfinite_count"] == 0
    kda = MicroHeadDPLR(groups=1, heads=2, width=8, blocks=2, rank=4, mode="kda")
    stats = kda.write_diagnostics(key, state=torch.tensor([torch.nan, torch.inf, 1.0]))
    assert stats["nonfinite_count"] == 2
    assert stats["delta_over_eta_mean"] == stats["delta_over_dmax_mean"] == 0


def test_directional_dplr_bound_gradients_and_ortho_read():
    torch.manual_seed(31)
    net = MicroHeadDPLR(
        groups=1, heads=2, width=32, blocks=2, rank=16, mode="dir_dplr",
        w_logit_max=0.0, multiscale_decay=True, decoupled_gate=True,
        ortho_read=True, alpha_local_only=True,
    )
    k, v = torch.randn(2, 1, 12, 32)
    q, local = torch.randn(2, 12, 2, 32)
    z = torch.randn(12, 2)
    out, _ = net.parallel_blend(k, v, q, z, local, chunk=6)
    out.square().mean().backward()
    assert torch.isfinite(net.d_up.grad).all() and net.d_up.grad.abs().max() > 0
    assert torch.isfinite(net.d_bias.grad).all() and net.d_bias.grad.abs().max() > 0

    counts = torch.arange(1, 13)
    blocks = local.unflatten(-1, (2, 16))
    with torch.no_grad():
        net.rel_w.normal_(0, 0.3)
        net.beta_rel_w.normal_(0, 0.3)
        r1 = torch.randn_like(blocks)
        r2 = torch.zeros_like(blocks)
        a1, _ = net.effective_gates(q, z, counts, r1, blocks)
        a2, _ = net.effective_gates(q, z, counts, r2, blocks)
        torch.testing.assert_close(a1, a2, atol=0, rtol=0)

        net.d_bias.normal_(0, 2.0)
        u, eta, log_w, delta = net.writes(k)
        w = log_w.exp()
        dmax = net._delta_bound(w.amax(-1, keepdim=True), eta)
        assert delta.norm(dim=-1, keepdim=True).mean() > dmax.mean()
        S = torch.randn(2, 16, 16, dtype=torch.float64)
        for t in range(12):
            SD = S * w[:, t].double().unsqueeze(1)
            p = torch.einsum("hvk,hk->hv", SD, u[:, t].double())
            vt = torch.randn(2, 16, dtype=torch.float64)
            et = eta[:, t, 0].double()
            S_next = (
                SD + et[:, None, None] * (vt - p).unsqueeze(-1) * u[:, t].double().unsqueeze(1)
                - p.unsqueeze(-1) * delta[:, t].double().unsqueeze(1)
            )
            lhs = S_next.square().sum((-1, -2))
            rhs = S.square().sum((-1, -2)) + et * vt.square().sum(-1)
            assert (lhs <= rhs + 1e-9).all()
            S = S_next
