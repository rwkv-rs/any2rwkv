"""Unit tests for MicroHeadDPLR, Lean P0 numerical invariants, and LESSPositiveState."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from any2rwkv.tmix import (
    LESSPositiveState,
    MicroHeadDPLR,
    chunk_dplr_parallel_reads,
    chunk_dplr_scan,
    micro_dplr,
    sequential_dplr_scan,
)
from paper.experiments.compact import CompactDraftGraphs, CompactDraftTree
from paper.experiments.grouped import GroupedState
from paper.experiments.longbench import blockwise_decode_step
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


requires_triton = pytest.mark.skipif(
    not torch.cuda.is_available() or micro_dplr.triton is None, reason="requires CUDA and Triton",
)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_triton)])
@torch.no_grad()
def test_binary_draft_tree(device):
    """Follow every branch using independent compact caches as an oracle."""
    torch.manual_seed(29)
    net = MicroHeadDPLR().to(device).eval()
    net.d_up.normal_(0, 0.25)
    net.w_up.normal_(0, 0.1)
    net.ratio[:, -2].fill_(0.2)
    net.rel_w.normal_(0, 0.05)
    geom = SimpleNamespace(
        num_kv_heads=2, kv_groups=4, attention_sink_size=1, sliding_window_size=4,
        heavy_hitter_slots=2, head_size=256, attn_scaling=256**-0.5,
    )
    # Start just before wrap. One group promotes the ring entry at slot 3,
    # the other drops it on an exact priority tie.
    score = torch.tensor([[[2., 1., 0., 3., 1., 1.], [1., 1., 0., 1., 1., 2.]]], device=device)
    key, value = torch.randn(2, 1, 2, 7, 256, device=device)
    cache = (torch.tensor([11], device=device), key, value, score)
    st = dict(geom=geom, cache=cache, count=torch.tensor([4], device=device),
              state=torch.randn(8, 64, 64, dtype=torch.float16, device=device))
    tree = CompactDraftTree(net, st, levels=3)
    ptr = tree.journal.parts.data_ptr()
    with pytest.raises(ValueError, match="prefill"):
        tree.reset(dict(st, cache=(cache[0] - 6, *cache[1:])))
    with pytest.raises(ValueError, match="window"):
        CompactDraftTree(net, st, levels=5)

    def tensors(row):
        return (*row["cache"], row["state"], row["count"])

    def clone(row):
        return dict(geom=geom, cache=tuple(x.clone() for x in row["cache"]),
                    state=row["state"].clone(), count=row["count"].clone())

    for levels in (3, 2):
        tree.reset(st)
        assert tree.journal.parts.data_ptr() == ptr
        saved = clone(st)
        frontier = [st]
        for _ in range(levels):
            children = [clone(parent) for parent in frontier for _ in range(2)]
            n = len(children)
            q = torch.randn(8, n, 256, device=device).transpose(0, 1)
            k, v = torch.randn(2, 2, n, 256, device=device).transpose(1, 2)
            actual = tree.advance(q, k, v)
            expected = torch.cat([
                blockwise_decode_step(net, child, q[j:j+1, None], k[j:j+1, None], v[j:j+1, None])
                for j, child in enumerate(children)
            ])
            torch.testing.assert_close(actual, expected[:, 0], atol=5e-4, rtol=1e-4)
            expected_priority = torch.cat([child["cache"][3] for child in children])
            torch.testing.assert_close(tree.priority, expected_priority, atol=2e-6, rtol=1e-5)
            frontier = children
        for a, b in zip(tensors(st), tensors(saved), strict=True):
            assert torch.equal(a, b)
        st = frontier[-1]


def test_binary_draft_limits():
    net = MicroHeadDPLR().eval()
    state = torch.zeros(8, 64, 64, dtype=torch.float16)
    with pytest.raises(ValueError, match="CUDA state"):
        CompactDraftGraphs(net, {"state": state}, None)
    with pytest.raises(ValueError, match="FP16"):
        micro_dplr.BinaryDPLRJournal(net, state.float(), levels=2)
    journal = micro_dplr.BinaryDPLRJournal(net, state, levels=2)
    assert journal.parts.nbytes == 10 * 1024
    with pytest.raises(ValueError, match="eviction"):
        journal.advance(torch.zeros(2, 1, 256), torch.zeros(2, 1, 256), torch.zeros(1, 8, 256))
    for n in (1, 2):
        journal.advance(torch.zeros(2, n, 256), torch.ones(2, n, 256), torch.randn(2 * n, 8, 256))
    with pytest.raises(ValueError, match="capacity"):
        journal.advance(torch.zeros(2, 4, 256), torch.ones(2, 4, 256), torch.randn(8, 8, 256))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_triton)])
@torch.no_grad()
def test_binary_draft_terminal_read(device):
    """Stopping at any level must give the same reads as continuing past it."""
    torch.manual_seed(37)
    net = MicroHeadDPLR().to(device).eval()
    net.d_up.normal_(0, 0.25)
    net.w_up.normal_(0, 0.1)
    root = torch.randn(8, 64, 64, device=device, dtype=torch.float16)
    full = micro_dplr.BinaryDPLRJournal(net, root, levels=6)
    inputs = []
    for level in range(6):
        n = 1 << level
        inputs.append((
            torch.randn(2, n, 256, device=device),
            torch.randn(2, n, 256, device=device),
            torch.randn(2 * n, 8, 256, device=device),
        ))
        expected = full.advance(*inputs[-1])
        short = micro_dplr.BinaryDPLRJournal(net, root, levels=level + 1)
        assert short.parts.nbytes == (n - 1) * 10 * 1024
        short.parts.fill_(torch.nan)
        for row in inputs:
            actual = short.advance(*row)
        assert torch.equal(actual, expected)
        assert torch.equal(short.parts, full.parts[:n - 1])
        with pytest.raises(ValueError, match="capacity"):
            short.advance(*inputs[-1])


@requires_triton
@torch.no_grad()
def test_binary_draft_graph_replay():
    """Replay after replacing the committed state and all draft inputs in place."""
    torch.manual_seed(31)
    net = MicroHeadDPLR().cuda().eval()
    net.d_up.normal_(0, 0.25)
    root = torch.randn(8, 64, 64, device="cuda", dtype=torch.float16)
    journal = micro_dplr.BinaryDPLRJournal(net, root, levels=2)
    inputs = [
        (
            torch.randn(2, n, 256, device="cuda"),
            torch.randn(n, 2, 512, device="cuda").transpose(0, 1)[..., ::2],
            torch.randn(2 * n, 8, 256, device="cuda"),
        )
        for n in (1, 2)
    ]

    def expand():
        journal.reset(root)
        return [journal.advance(*row) for row in inputs]

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        expand()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = expand()
    torch.cuda.current_stream().wait_stream(stream)
    root.normal_()
    for row in inputs:
        for tensor in row:
            tensor.normal_()
    graph.replay()
    parents = [root]
    for actual, (k, v, q) in zip(outputs, inputs, strict=True):
        children = []
        for i in range(len(q)):
            p = i // 2
            expected, state, _ = net.sequential_reads(
                k[:, p:p+1], v[:, p:p+1], q[i:i+1], initial_state=parents[p], use_triton=False,
            )
            torch.testing.assert_close(actual[i], expected[0], atol=5e-4, rtol=1e-4)
            children.append(state)
        parents = children


@requires_triton
@torch.no_grad()
def test_binary_draft_shared_graphs():
    """Compare mixed replay depths with eager expansion after changing the root in place."""
    torch.manual_seed(47)
    net = MicroHeadDPLR().cuda().eval()
    net.d_up.normal_(0, 0.25)
    net.ratio[:, -2].fill_(0.2)
    geom = SimpleNamespace(attention_sink_size=1, sliding_window_size=4,
                           heavy_hitter_slots=2, attn_scaling=256**-0.5)
    keys, values = torch.randn(2, 1, 2, 7, 256, device="cuda")
    cache = (torch.tensor([11], device="cuda"), keys, values, torch.rand(1, 2, 6, device="cuda"))
    st = dict(geom=geom, cache=cache, count=torch.tensor([4], device="cuda"),
              state=torch.randn(8, 64, 64, dtype=torch.float16, device="cuda"))
    pair = torch.tensor([3, 7], device="cuda")
    projection = torch.randn(256, 12, 256, device="cuda")

    def build(tree, depth):
        paths = pair[:, None]
        for _ in range(depth - 1):
            q, k, v = projection.index_select(0, paths[:, -1]).split((8, 2, 2), 1)
            ids = tree.advance(q, k, v)[:, 0].topk(2).indices
            paths = torch.cat((paths.repeat_interleave(2, dim=0), ids.reshape(-1, 1)), 1)
        return paths

    graphs = CompactDraftGraphs(net, st, build)
    assert len({g.pool() for g in graphs._graphs.values()}) == 1
    assert graphs._tree.journal.parts.nbytes == 10 * 1024
    out = torch.empty(8, 3, dtype=torch.long, device="cuda")
    saved = torch.empty_like(out)
    for _ in range(2):
        cache[0].add_(1)
        keys.normal_()
        st["state"].normal_()
        pair.add_(1)
        projection.normal_()
        inputs = (*cache, st["state"], st["count"])
        before = [t.clone() for t in inputs]
        full = build(CompactDraftTree(net, st), 3)
        assert graphs.replay(7, saved) == 3
        for n in (1, 3, 0, 2, 1, 2, 3):
            assert graphs.replay(n, out) == n
            assert torch.equal(out[:, :n], full[:, :n])
            assert not out[:, n:].count_nonzero()
            assert torch.equal(saved, full)
        assert all(torch.equal(a, b) for a, b in zip(inputs, before, strict=True))
    with pytest.raises(ValueError, match="budget"):
        graphs.replay(-1, out)
    with pytest.raises(ValueError, match="output"):
        graphs.replay(1, out[:, :1])
    with torch.cuda.stream(torch.cuda.Stream()), pytest.raises(RuntimeError, match="stream"):
        graphs.replay(2, out)


@requires_triton
@pytest.mark.parametrize("groups,heads", [(2, 8), (4, 24)])
@pytest.mark.parametrize("mode", ["ortho_dplr", "kda"])
@pytest.mark.parametrize("state_dtype,count_mode,length", [
    (torch.float16, "raw", 67),
    (torch.bfloat16, "neff_unit", 67),
    (torch.float32, "neff_eta", 512),
    (torch.float16, "neff_unit_groupmean", 7),
])
@torch.no_grad()
def test_triton_sequential_blend(groups, heads, mode, state_dtype, count_mode, length):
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
    kernel = micro_dplr._sequential_reads_kernel
    with patch.object(kernel, "run", wraps=kernel.run) as launch:
        ref, ref_state = net.sequential_blend(*args, **opts, use_triton=False)
        launch.assert_not_called()
        out, state = net.sequential_blend(*args, **opts, use_triton=True)
        launch.assert_called_once()
    torch.testing.assert_close(out, ref, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(state, ref_state, atol=2e-6, rtol=1e-5)


@requires_triton
@pytest.mark.parametrize("length,dtype", [
    (0, torch.float16), (1, torch.float16), (7, torch.bfloat16), (4096, torch.float16),
])
def test_triton_rounded_reads_and_writeback_observer(length, dtype):
    from paper.experiments.run_2b_fp16_suite import Writebacks

    torch.manual_seed(7)
    net = MicroHeadDPLR(groups=1, heads=2, width=8, blocks=2, rank=4, dynamic_gate=False).cuda()
    # Zero keys and queries select the first state row exactly. A unit gate
    # exposes every rounded write with no readout reduction error.
    k = torch.zeros(1, length, 8, device="cuda")
    q = torch.zeros(length, 2, 8, device="cuda")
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
