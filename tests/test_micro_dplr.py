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
from paper.experiments import longbench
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
            (longbench._decode_logz_kernel, (1443,)),
            (micro_dplr._decode_writes_kernel, (2, 4, 256, 64, "bfloat16", "dir_dplr", 0., 1.)),
            (micro_dplr._decode_writes_kernel, (2, 2, 64, 128, "float32", "ortho_dplr", -3., 1.)),
            (micro_dplr._decode_writes_kernel, (2, 2, 64, 256, "float32", "kda", -3., 1.)),
            (micro_dplr._decode_reads_kernel, (2, 4, 4, 256, 64, "bfloat16", 10)),
            (micro_dplr._decode_blend_kernel, (2, 8, 4, 64, "neff_unit_groupmean", 3, True,
                                              True, True, True, True, False, False, False, 0.4)),
            (micro_dplr._decode_blend_kernel, (2, 4, 2, 32, "raw", None, False,
                                              False, False, False, False, True, True, True, 0.4)),
            (micro_dplr._recurrent_kernel, (2, 4, 4, 64, 64, "bfloat16", "float16",
                                           "float16", True, "raw", True, True)),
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


@pytest.mark.parametrize("chunk", [16, 32])
@pytest.mark.parametrize("dk,dv,queries", [(64, 64, 4), (128, 32, 2), (256, 256, 4)])
@pytest.mark.parametrize("log_space", [False, True])
def test_tilelang_prefill_lowering(chunk, dk, dv, queries, log_space):
    target = tilelang.tvm.target.Target({"kind": "cuda", "arch": "sm_120"})
    with target:
        for fn, args in [
            (micro_dplr._dplr_chunk_kernel, (chunk, dk, dv, log_space, dk != 256)),
            (micro_dplr._dplr_boundary_kernel, (chunk, dk, dv, dk != 64, log_space)),
            (micro_dplr._dplr_read_kernel, (chunk, dk, dv, queries, log_space)),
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


def _serving_net(mode, rank, **options):
    net = MicroHeadDPLR(2, 4, 64, 2, rank, mode, **options).eval()
    with torch.no_grad():
        for name in ("w_up", "d_up", "k_up", "q_up", "k_bias", "q_bias", "d_bias",
                     "ctrl_delta", "init_delta", "control", "ratio", "beta_ratio",
                     "rel_w", "beta_rel_w"):
            if hasattr(net, name):
                getattr(net, name).normal_(0, 0.08)
        net.scale.uniform_(0.4, 1.4)
        net.gain.uniform_(0.7, 1.2)
        if net.decoupled_gate:
            net.beta_scale.uniform_(0.7, 1.2)
    return net


@pytest.mark.parametrize("mode", ["ortho_dplr", "dir_dplr", "kda"])
@pytest.mark.parametrize("rank,multiscale", [(64, True), (128, True), (256, False)])
@pytest.mark.parametrize("count_mode", ["raw", "neff_unit", "neff_unit_groupmean", "neff_eta"])
@torch.no_grad()
def test_chunk_prefill_fp64(mode, rank, multiscale, count_mode):
    torch.manual_seed(317)
    net = _serving_net(mode, rank, multiscale_decay=multiscale,
                       w_logit_max=0.0 if multiscale else -3.0)
    batch, length = 2, 37
    k, v = torch.randn(2, batch, 2, length, 64, dtype=torch.float64)
    q = torch.randn(batch, length, 4, 64, dtype=torch.float64)
    valid = torch.rand(batch, length) > 0.3
    valid[0] = False
    valid[1, -1] = True
    state = torch.randn(batch, 4, rank, 32, dtype=torch.float64)
    count = (torch.tensor([7, 11]) if count_mode == "raw" else
             torch.rand(batch, 2, 2, dtype=torch.float64) + 1)
    opts = dict(initial_state=state, initial_count=count, valid=valid, count_mode=count_mode,
                state_dtype=torch.float64, use_kernel=False)
    ref = net.sequential_reads(k, v, q, compute_dtype=torch.float64, **opts)
    out, final, counts = net.chunk_prefill_reads(k, v, q, chunk=16, **opts)
    assert out.dtype == final.dtype == torch.float64
    for actual, expected in zip((out, final, counts), ref, strict=True):
        assert (actual - expected).abs().max().item() < 1e-11
    assert torch.equal(final[0], state[0])
    assert torch.equal(counts[0], count[0].expand_as(counts[0]))
    if count_mode == "raw":
        assert torch.equal(counts, count[:, None] + valid.cumsum(1))


@pytest.mark.parametrize("saturate", [False, True])
@torch.no_grad()
def test_chunk_prefill_multiscale_factored(saturate):
    torch.manual_seed(318)
    net = _serving_net("dir_dplr", 64, multiscale_decay=True, w_logit_max=0.0)
    if saturate:
        net.w_bias.fill_(20)  # w = 0.5 throughout the first two complete chunks.
    batch, length = 2, 257
    k, v = torch.randn(2, batch, 2, length, 64)
    q = torch.randn(batch, length, 4, 64)
    state = torch.randn(batch, 4, 64, 32) * 0.1
    valid = torch.rand(batch, length) > 0.2
    valid[:, :32] = True
    opts = dict(initial_state=state, initial_count=7, valid=valid, use_kernel=False)
    ref = net.sequential_reads(k, v, q, compute_dtype=torch.float64,
                               state_dtype=torch.float64, **opts)
    for dtype, tol in [(torch.float32, 1e-5), (torch.float64, 1e-11)]:
        with (
            patch.object(micro_dplr, "_wy_reads", wraps=micro_dplr._wy_reads) as wy,
            patch.object(net, "writes", wraps=net.writes) as writes,
            patch.object(net, "reads", wraps=net.reads) as reads,
        ):
            result = net.chunk_prefill_reads(k, v, q, state_dtype=dtype, **opts)
        assert wy.call_args.args[0].size(2) == 16
        assert wy.call_args.args[-1] is False
        assert writes.call_count == reads.call_count == int(dtype == torch.float64)
        for actual, expected in zip(result, ref, strict=True):
            assert (actual - expected).abs().max().item() < tol


@pytest.mark.parametrize("length,chunk,w_logit_max,log_space", [
    (0, 32, -3.0, False), (73, 32, -3.0, False), (73, 32, 0.0, True),
    (73, 8, 1.0, True), (165, 160, 0.0, True),
])
@torch.no_grad()
def test_chunk_prefill_fp32_carry(length, chunk, w_logit_max, log_space):
    torch.manual_seed(318)
    net = _serving_net("dir_dplr", 64, multiscale_decay=w_logit_max >= 0,
                       w_logit_max=w_logit_max)
    if w_logit_max >= 0:
        net.w_bias.fill_(20)  # exp(-160 * log(2)) underflows in FP32.
    k, v = torch.randn(2, 2, length, 64)
    q = torch.randn(length, 4, 64)
    state = torch.randn(4, 64, 32) * 0.1
    opts = dict(initial_state=state, initial_count=9, use_kernel=False)
    ref = net.sequential_reads(k, v, q, state_dtype=torch.float32, **opts)
    with patch.object(micro_dplr, "_wy_reads", wraps=micro_dplr._wy_reads) as wy:
        out, final, counts = net.chunk_prefill_reads(k, v, q, chunk=chunk, **opts)
    if length:
        assert wy.call_args.args[0].size(2) == chunk
        assert wy.call_args.args[-1] is log_space
    torch.testing.assert_close(out, ref[0], rtol=3e-4, atol=3e-5)
    assert final.dtype == torch.float16
    torch.testing.assert_close(final.float(), ref[1], rtol=6e-4, atol=3e-6)
    assert torch.equal(counts, ref[2])


@torch.no_grad()
def test_frozen_decode_cache_lifetime():
    net = MicroHeadDPLR().eval()
    checkpoint = net.state_dict()
    cache = net.prepare_decode_cache()
    assert cache is net.prepare_decode_cache()
    assert cache.key_weight.shape == (2, 4, 256, 194)
    assert cache.query_weight.shape == (8, 4, 256, 64)
    assert all(t.dtype == torch.float32 and not t.requires_grad for t in cache)
    assert net.state_dict().keys() == checkpoint.keys()
    net.train()
    assert net._decode_cache is None
    net.k_bias.add_(1)
    other = net.eval().prepare_decode_cache()
    torch.testing.assert_close(other.key_bias[..., :64], cache.key_bias[..., :64] + 1)
    net.invalidate_decode_cache()
    assert net._decode_cache is None
    net.prepare_decode_cache()
    net.load_state_dict(checkpoint)
    assert net._decode_cache is None
    net.prepare_decode_cache()
    net.double()
    assert net._decode_cache is None


def _decode_reference(net, key, value, q, logz, local, state, count, count_mode, readout_mode,
                      valid, state_dtype):
    reads, final, counts = net.sequential_reads(
        key.unsqueeze(2), value.unsqueeze(2), q[:, None], initial_state=state,
        initial_count=count, count_mode=count_mode, valid=None if valid is None else valid[:, None],
        state_dtype=state_dtype, use_kernel=False,
    )
    routed = net.format_counts(counts[:, 0], count_mode=count_mode, clamp_counts=3)
    ref = net.blend_reads(q, logz, routed, reads[:, 0], local.unflatten(-1, (2, 32)),
                          readout_mode=readout_mode, linear_scale=0.27)
    if valid is not None:
        ref = torch.where(valid[:, None, None], ref, local)
    return ref, final, counts[:, 0]


@pytest.mark.parametrize("batch", [1, 4])
@pytest.mark.parametrize("mode,rank,count_mode,readout_mode,options", [
    ("ortho_dplr", 64, "raw", "learned", {}),
    ("dir_dplr", 128, "neff_eta", "learned",
     dict(decoupled_gate=True, ortho_read=True, alpha_local_only=True)),
    ("kda", 256, "neff_unit_groupmean", "learned", dict(decoupled_gate=True)),
    ("dir_dplr", 64, "neff_unit", "zero_read", dict(decoupled_gate=True, count_free=True)),
    ("ortho_dplr", 128, "raw", "linear", dict(indep_qk_rank=0, dynamic_gate=False)),
    ("dir_dplr", 64, "raw", "learned", dict(ortho_read=True, zero_read=True)),
    ("kda", 64, "raw", "learned", dict(decoupled_gate=True, dynamic_gate=False)),
])
@torch.no_grad()
def test_folded_decode(batch, mode, rank, count_mode, readout_mode, options):
    torch.manual_seed(319)
    net = _serving_net(mode, rank, w_logit_max=0.0, multiscale_decay=True, **options)
    key, value = torch.randn(2, batch, 2, 64)
    q, local = torch.randn(2, batch, 4, 64)
    logz = torch.randn(batch, 4)
    state = torch.randn(batch, 4, rank, 32) * 0.1
    count = torch.arange(batch) + 5 if count_mode == "raw" else torch.rand(batch, 2, 2) * 6
    valid = torch.tensor([True, False, True, True])[:batch]
    # Compare every projected channel even if zero_read hides it in the output.
    cache = net.prepare_decode_cache()
    u, eta, w, delta, r = net._folded_projections(key, q, cache)
    ref_u, ref_eta, ref_lw, ref_delta = net.writes(key.transpose(0, 1))
    for actual, expected in [(u, ref_u), (eta, ref_eta), (w, ref_lw.exp()), (delta, ref_delta)]:
        if expected is None:
            assert actual is None
        else:
            assert (actual.flatten(1, 2) - expected.transpose(0, 1)).abs().max() < 1e-5
    rq = net.reads(q).permute(2, 0, 3, 1, 4).flatten(1, 2)
    assert (r - rq).abs().max() < 1e-5
    args = key, value, q, logz, local
    opts = dict(state=state, count=count, valid=valid, count_mode=count_mode,
                state_dtype=torch.float32, readout_mode=readout_mode)
    ref = _decode_reference(net, *args, **opts)
    with patch.object(net, "writes", side_effect=AssertionError("unfolded projection")):
        result = net.decode_step_fast(*args, **opts, cap=3, linear_scale=0.27, use_kernel=False)
    for actual, expected in zip(result, ref, strict=True):
        assert (actual - expected).abs().max().item() < 1e-5
    assert torch.equal(result[1][~valid], state[~valid])
    assert torch.equal(result[2][~valid], count[~valid])
    assert torch.equal(result[0][~valid], local[~valid])



@pytest.mark.parametrize("batch", [1, 4])
@torch.no_grad()
def test_decode_fp16_write_before_read(batch):
    """Unit gate and first-row projections expose the persistent state in the output."""
    torch.manual_seed(322)
    net = MicroHeadDPLR(dynamic_gate=False).eval()
    net.gain.fill_(2)
    key = torch.zeros(batch, 2, 256)
    q = torch.zeros(batch, 8, 256)
    state = None
    count = None
    for step in range(3):
        value = torch.randn_like(key)
        ref, expected, _ = net.sequential_reads(
            key[:, :, None], value[:, :, None], q[:, None], initial_state=state,
            initial_count=count, use_kernel=False,
        )
        out, state, count = net.decode_step_fast(
            key, value, q, q[..., 0], q, state=state, count=count, use_kernel=False,
        )
        assert state.dtype == torch.float16 and state.nbytes == batch * 65536
        assert torch.equal(state, expected)
        assert torch.equal(out, ref[:, 0].flatten(2))
        assert torch.equal(count, torch.full((batch,), step + 1))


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


@requires_cuda
@pytest.mark.parametrize("mode,rank,count_mode", [
    ("ortho_dplr", 64, "raw"), ("dir_dplr", 64, "neff_eta"), ("dir_dplr", 128, "neff_eta"),
    ("kda", 256, "neff_unit"), ("ortho_dplr", 64, "neff_unit_groupmean"),
])
@torch.no_grad()
def test_tilelang_chunk_prefill(mode, rank, count_mode):
    torch.manual_seed(320)
    multi = count_mode != "raw"
    net = _serving_net(mode, rank, multiscale_decay=multi, w_logit_max=0.0 if multi else -3.).cuda()
    k, v = torch.randn(2, 2, 2, 67, 64, device="cuda", dtype=torch.bfloat16)
    q = torch.randn(2, 67, 4, 64, device="cuda")
    state = torch.randn(2, 4, rank, 32, device="cuda") * 0.1
    count = (torch.arange(2, device="cuda") + 1 if not multi else
             torch.rand(2, 2, 2, device="cuda"))
    valid = torch.rand(2, 67, device="cuda") > 0.3
    valid[0] = False
    opts = dict(initial_state=state, initial_count=count, count_mode=count_mode,
                state_dtype=torch.float32, valid=valid)
    ref = net.sequential_reads(k, v, q, **opts, use_kernel=False)
    with patch.object(micro_dplr, "_dplr_read_kernel", wraps=micro_dplr._dplr_read_kernel) as read:
        chunk = 32 if count_mode == "neff_unit_groupmean" else None
        result = net.chunk_prefill_reads(k, v, q, **opts, chunk=chunk, use_kernel=True)
        read.assert_called_once()
    for actual, expected in zip(result, ref, strict=True):
        torch.testing.assert_close(actual, expected, rtol=3e-4, atol=3e-5)
    assert torch.equal(result[1][0], state[0])
    if not multi:
        assert torch.equal(result[2], ref[2])


@requires_cuda
@pytest.mark.parametrize("mode,rank,count_mode,readout_mode,options", [
    ("ortho_dplr", 64, "raw", "learned", {}),
    ("dir_dplr", 128, "neff_eta", "learned",
     dict(ortho_read=True, decoupled_gate=True, alpha_local_only=True)),
    ("kda", 256, "neff_unit_groupmean", "zero_read", dict(decoupled_gate=True)),
    ("kda", 64, "neff_unit", "linear", dict(dynamic_gate=False, count_free=True)),
])
@torch.no_grad()
def test_tilelang_fused_decode(mode, rank, count_mode, readout_mode, options):
    torch.manual_seed(321)
    net = _serving_net(mode, rank, multiscale_decay=True, w_logit_max=0.0, **options).cuda()
    k, v = torch.randn(2, 4, 2, 64, device="cuda", dtype=torch.bfloat16)
    q, local = torch.randn(2, 4, 4, 64, device="cuda")
    logz = torch.randn(4, 4, device="cuda")
    state = torch.randn(4, 4, rank, 32, device="cuda", dtype=torch.float16) * 0.1
    count = (torch.arange(4, device="cuda") + 5 if count_mode == "raw"
             else torch.rand(4, 2, 2, device="cuda") * 5)
    valid = torch.tensor([True, False, True, True], device="cuda")
    opts = dict(state=state, count=count, valid=valid, count_mode=count_mode,
                state_dtype=torch.float16, readout_mode=readout_mode)
    args = k, v, q, logz, local
    ref = _decode_reference(net, *args, **opts)
    with patch.object(micro_dplr, "_decode_blend_kernel",
                      wraps=micro_dplr._decode_blend_kernel) as blend:
        out, final, counts = net.decode_step_fast(
            *args, **opts, cap=3, linear_scale=0.27, use_kernel=True,
        )
        blend.assert_called_once()
    torch.testing.assert_close(out, ref[0], rtol=5e-4, atol=3e-4)
    torch.testing.assert_close(final, ref[1], rtol=1e-3, atol=2e-5)
    torch.testing.assert_close(counts, ref[2], rtol=3e-5, atol=3e-6)
    assert torch.equal(out[1], local[1]) and torch.equal(final[1], state[1])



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
