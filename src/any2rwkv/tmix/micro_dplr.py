"""KV-group shared micro-head orthogonal-erase DPLR and byte-matched LESS positive baselines."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
except ImportError:
    triton = None


_ORIG_TENSOR_TO = torch.Tensor.to
_COUNT_MODES = ("raw", "neff_unit", "neff_unit_groupmean", "neff_eta")


def chunk_dplr_scan(
    u: torch.Tensor,
    v: torch.Tensor,
    eta: torch.Tensor,
    log_w: torch.Tensor,
    delta: torch.Tensor | None = None,
    chunk: int = 32,
) -> torch.Tensor:
    """Chunk-parallel boundary scan for decay-then-erase and orthogonal-erase DPLR.

    In key-by-value layout ``M_t = S_t^T`` of shape ``[H, dk, dv]``:
        ``X = diag(w_t) M_{t-1}``
        ``p_t = u_t^T X``
        ``M_t = X + (eta_t u_t) v_t^T - (eta_t u_t + delta_t) p_t``

    Returns states at chunk boundaries ``c * chunk - 1`` with shape ``[H, T // chunk, dk, dv]``.
    """
    heads, length, dk = u.shape
    dv = v.size(-1)
    steps = length // chunk
    if not steps:
        return u.new_empty(heads, 0, dk, dv)
    usable = steps * chunk
    dtype, device = u.dtype, u.device

    u_b = u[:, :usable].unflatten(1, (steps, chunk))
    v_b = v[:, :usable].unflatten(1, (steps, chunk))
    eta_b = eta[:, :usable].unflatten(1, (steps, chunk))
    lw_b = log_w[:, :usable].unflatten(1, (steps, chunk))

    k_b = eta_b * u_b
    a_b = k_b if delta is None else k_b + delta[:, :usable].unflatten(1, (steps, chunk))

    ell = lw_b.cumsum(dim=2)
    tril_strict = torch.ones(chunk, chunk, dtype=torch.bool, device=device).tril(-1)
    diff = (ell.unsqueeze(3) - ell.unsqueeze(2)).clamp_max(0.0)
    decay_pair = torch.where(
        tril_strict[None, None, :, :, None], diff.exp(), torch.zeros(1, dtype=dtype, device=device),
    )

    u_dec = u_b.unsqueeze(3) * decay_pair
    lower = (u_dec * a_b.unsqueeze(2)).sum(-1)
    kernel = (u_dec * k_b.unsqueeze(2)).sum(-1)

    eye_c = torch.eye(chunk, dtype=dtype, device=device)
    solved = torch.linalg.solve_triangular(
        lower + eye_c, torch.cat((kernel @ v_b, u_b * ell.exp()), dim=-1),
        upper=False, unitriangular=True,
    )
    p_v, p_s = solved.split([dv, dk], dim=-1)

    end_ell = ell[:, :, -1:, :]
    to_end = (end_ell - ell).clamp_max(0.0).exp()
    a_end = a_b * to_end
    k_end = k_b * to_end

    t_chunk = torch.diag_embed(end_ell.squeeze(2).exp()) - a_end.mT @ p_s
    b_chunk = k_end.mT @ v_b - a_end.mT @ p_v

    state = u.new_zeros(heads, dk, dv)
    states = []
    for s in range(steps):
        state = torch.baddbmm(b_chunk[:, s], t_chunk[:, s], state)
        states.append(state)
    return torch.stack(states, dim=1)


def chunk_dplr_parallel_reads(
    u: torch.Tensor,
    v: torch.Tensor,
    eta: torch.Tensor,
    log_w: torch.Tensor,
    reads: torch.Tensor,
    delta: torch.Tensor | None = None,
    chunk: int = 32,
    s_batch: int | None = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact causal per-token readouts ``reads[:, t] @ M_t`` (inclusive of write ``t``).

    ``s_batch`` limits the number of chunks per triangular solve. Input projections,
    outputs and the autograd graph can still grow with sequence length.
    """
    heads, length, dk = u.shape
    dv = v.size(-1)
    steps = (length + chunk - 1) // chunk
    if not steps:
        return u.new_empty(heads, 0, reads.size(2), dv), u.new_zeros(heads, dk, dv)
    pad = steps * chunk - length
    dtype, device = u.dtype, u.device

    def pad_blocks(x: torch.Tensor, fill: float = 0.0) -> torch.Tensor:
        if pad == 0:
            return x.unflatten(1, (steps, chunk))
        padding = [0] * (2 * x.ndim)
        padding[2 * (x.ndim - 2) + 1] = pad
        return F.pad(x, padding, value=fill).unflatten(1, (steps, chunk))

    u_b = pad_blocks(u)
    v_b = pad_blocks(v)
    eta_b = pad_blocks(eta)
    lw_b = pad_blocks(log_w, fill=0.0)
    r_b = pad_blocks(reads)
    k_b = eta_b * u_b
    a_b = k_b if delta is None else k_b + pad_blocks(delta)

    tril_strict = torch.ones(chunk, chunk, dtype=torch.bool, device=device).tril(-1)
    tril_incl = torch.ones(chunk, chunk, dtype=torch.bool, device=device).tril(0)
    eye_c = torch.eye(chunk, dtype=dtype, device=device)

    step_span = steps if s_batch is None else max(1, s_batch)
    state = u.new_zeros(heads, dk, dv)
    out_chunks = []

    for s0 in range(0, steps, step_span):
        s1 = min(steps, s0 + step_span)
        ub, vb, lwb = u_b[:, s0:s1], v_b[:, s0:s1], lw_b[:, s0:s1]
        ab, kb, rb = a_b[:, s0:s1], k_b[:, s0:s1], r_b[:, s0:s1]

        ell = lwb.cumsum(dim=2)
        diff = (ell.unsqueeze(3) - ell.unsqueeze(2)).clamp_max(0.0)
        decay_strict = torch.where(
            tril_strict[None, None, :, :, None], diff.exp(),
            torch.zeros(1, dtype=dtype, device=device),
        )
        decay_incl = torch.where(
            tril_incl[None, None, :, :, None], diff.exp(),
            torch.zeros(1, dtype=dtype, device=device),
        )

        lower = ((ub.unsqueeze(3) * decay_strict) * ab.unsqueeze(2)).sum(-1)
        kernel = ((ub.unsqueeze(3) * decay_strict) * kb.unsqueeze(2)).sum(-1)
        solved = torch.linalg.solve_triangular(
            lower + eye_c, torch.cat((kernel @ vb, ub * ell.exp()), dim=-1),
            upper=False, unitriangular=True,
        )
        p_v, p_s = solved.split([dv, dk], dim=-1)

        end_ell = ell[:, :, -1:, :]
        to_end = (end_ell - ell).clamp_max(0.0).exp()
        a_end, k_end = ab * to_end, kb * to_end
        t_chunk = torch.diag_embed(end_ell.squeeze(2).exp()) - a_end.mT @ p_s
        b_chunk = k_end.mT @ vb - a_end.mT @ p_v

        entering = []
        for s in range(s1 - s0):
            entering.append(state)
            state = torch.baddbmm(b_chunk[:, s], t_chunk[:, s], state)
        entering_t = torch.stack(entering, dim=1)

        p_full = p_v + p_s @ entering_t
        term1 = torch.einsum("hbcqd,hbdv->hbcqv", rb * ell.exp().unsqueeze(3), entering_t)
        w_k = torch.einsum("hbtqd,hbtsd->hbtqs", rb, decay_incl * kb.unsqueeze(2))
        w_a = torch.einsum("hbtqd,hbtsd->hbtqs", rb, decay_incl * ab.unsqueeze(2))
        term23 = (
            torch.einsum("hbtqs,hbsv->hbtqv", w_k, vb)
            - torch.einsum("hbtqs,hbsv->hbtqv", w_a, p_full)
        )
        out_chunks.append(term1 + term23)

    return torch.cat(out_chunks, dim=1).flatten(1, 2)[:, :length], state


@torch.no_grad()
def sequential_dplr_scan(
    u: torch.Tensor,
    v: torch.Tensor,
    eta: torch.Tensor,
    log_w: torch.Tensor,
    delta: torch.Tensor | None = None,
    *,
    chunk: int = 1,
    state_dtype: torch.dtype = torch.float16,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Return complete chunk boundaries and the final state including any partial chunk."""
    heads, length, dk = u.shape
    dv = v.size(-1)
    comp_dtype = torch.float64 if state_dtype == torch.float64 else torch.float32
    state = torch.zeros(heads, dk, dv, dtype=state_dtype, device=u.device)
    outs = []
    overflows = 0
    for t in range(length):
        w_t = log_w[:, t].to(comp_dtype).exp().unsqueeze(-1)
        decayed = w_t * state.to(comp_dtype)
        u_t = u[:, t].to(comp_dtype)
        v_t = v[:, t].to(comp_dtype)
        eta_t = eta[:, t].to(comp_dtype)
        pred = (u_t.unsqueeze(1) @ decayed).squeeze(1)
        a_t = eta_t * u_t if delta is None else eta_t * u_t + delta[:, t].to(comp_dtype)
        nxt = (
            decayed + (eta_t * u_t).unsqueeze(-1) * v_t.unsqueeze(1)
            - a_t.unsqueeze(-1) * pred.unsqueeze(1)
        )
        if state_dtype == torch.float16 and nxt.abs().max().item() > 65504.0:
            overflows += 1
        state = nxt.to(state_dtype)
        if (t + 1) % chunk == 0:
            outs.append(state.to(comp_dtype))
    boundaries = torch.stack(outs, dim=1) if outs else state[:, None].to(comp_dtype)[:, :0]
    return boundaries, state, overflows


if triton is not None:
    @triton.jit
    def _split_four(x):
        even, odd = tl.split(tl.reshape(x, (x.shape[0], x.shape[1] // 4, 2, 2)))
        x0, x2 = tl.split(even)
        x1, x3 = tl.split(odd)
        return x0, x1, x2, x3

    @triton.jit
    def _sequential_reads_kernel(
        U, V, Eta, LogW, Delta, R, Reads, State, Counts,
        length, stride_vg, stride_vt, stride_vd, BLOCKS: tl.constexpr, Q_PER_GROUP: tl.constexpr,
        DK: tl.constexpr, DV: tl.constexpr, BV: tl.constexpr, COUNT_MODE: tl.constexpr,
    ):
        # Value columns evolve independently. Each program keeps all keys for its
        # columns in registers through the entire sequence, including readout.
        tile = tl.program_id(0)
        h = tl.program_id(1)
        h_tot = tl.num_programs(1)
        group = h // BLOCKS
        block = h % BLOCKS
        k = tl.arange(0, DK)
        j = tile * BV + tl.arange(0, BV)
        v_ptr = V + group * stride_vg + (block * DV + j) * stride_vd
        state = tl.full((BV, DK), 0.0, tl.float32)
        n_cur = 0.0

        for t in tl.range(length, num_stages=3):
            t64 = t.to(tl.int64)
            row = h.to(tl.int64) * length + t64
            u = tl.load(U + row * DK + k)
            w = libdevice.exp(tl.load(LogW + row * DK + k))
            eta = tl.load(Eta + row)
            v = tl.load(v_ptr + t64 * stride_vt).to(tl.float32)
            decayed = w[None, :] * state
            if DK >= 4:
                # Match the four-key FP32 partials of the CUDA batched GEMV.
                u0, u1, u2, u3 = _split_four(u[None, :])
                d0, d1, d2, d3 = _split_four(decayed)
                partial = tl.fma(u1, d1, u0 * d0)
                partial = tl.fma(u2, d2, partial)
                pred = tl.sum(tl.fma(u3, d3, partial), axis=1)
            else:
                pred = tl.sum(u[None, :] * decayed, axis=1)
            key = eta * u
            a = key
            if Delta is not None:
                a = key + tl.load(Delta + row * DK + k)
            nxt = decayed + key[None, :] * v[:, None] - a[None, :] * pred[:, None]
            # Both the inclusive read and the next step see the stored precision.
            state = nxt.to(State.dtype.element_ty).to(tl.float32)

            for q in tl.static_range(Q_PER_GROUP):
                head = (group * Q_PER_GROUP + q) * BLOCKS + block
                r = tl.load(R + (head.to(tl.int64) * length + t64) * DK + k)
                read = tl.sum(r[None, :] * state, axis=1)
                tl.store(Reads + (t64 * h_tot * Q_PER_GROUP + head) * DV + j, read)

            if COUNT_MODE != 0:
                if tile == 0:
                    inc = eta if COUNT_MODE == 2 else 1.0
                    n_cur = tl.sum(u * u * w, axis=0) * n_cur + inc
                    tl.store(Counts + t64 * h_tot + h, n_cur)

        tl.store(State + (h * DK + k[:, None]) * DV + j[None, :], tl.trans(state))

    # Binary Qwen draft: 8 micro-heads of 64 x 64, five FP32 vectors per head.
    # Replay one column tile from the immutable root, rounding after *every* write.
    @triton.jit
    def _draft_tile(root, parts, path, head, row, col, LEVEL: tl.constexpr):
        state = tl.load(root + head * 64 * 64 + row[:, None] * 64 + col[None, :]).to(tl.float32)
        for level in tl.static_range(LEVEL):
            node = (1 << level) - 1 + (path >> (LEVEL - 1 - level))
            base = parts + (node * 5 * 8 + head) * 64
            w = tl.load(base + row)
            a = tl.load(base + 512 + row)
            v = tl.load(base + 2 * 512 + col)
            b = tl.load(base + 3 * 512 + row)
            p = tl.load(base + 4 * 512 + col)
            state = (
                ((state * w[:, None] + a[:, None] * v[None, :]) - b[:, None] * p[None, :])
                .to(tl.float16)
                .to(tl.float32)
            )
        return state

    @triton.jit
    def _draft_update_read(
        root, parts, U, Eta, LogW, Delta, V, R, Out,
        VG: tl.constexpr, VP: tl.constexpr, VC: tl.constexpr,
        LEVEL: tl.constexpr, LAST: tl.constexpr, SPLITS: tl.constexpr, WIDTH: tl.constexpr,
    ):
        col = tl.program_id(0) * WIDTH + tl.arange(0, WIDTH)
        head = tl.program_id(1)
        parent = tl.program_id(2) // SPLITS
        split = tl.program_id(2) % SPLITS
        row = tl.arange(0, 64)
        # Replay earlier writes once per tile and query subset.
        state = _draft_tile(root, parts, parent >> 1, head, row, col, LEVEL)
        idx = head * (1 << LEVEL) + parent
        u = tl.load(U + idx * 64 + row)
        decay = libdevice.exp(tl.load(LogW + idx * 64 + row))
        decayed = state * decay[:, None]
        pred = tl.sum(decayed * u[:, None], axis=0)
        eta = tl.load(Eta + idx)
        a = eta * u
        b = a + tl.load(Delta + idx * 64 + row)
        # Consume [group, parent, channel] without transposing the value bank.
        offset = (head // 4) * VG + parent * VP + ((head % 4) * 64 + col) * VC
        v = tl.load(V + offset).to(tl.float32)
        updated = (
            (decayed + a[:, None] * v[None, :] - b[:, None] * pred[None, :])
            .to(tl.float16)
            .to(tl.float32)
        )
        if not LAST and split == 0:
            # Each column tile owns a disjoint slice of the five factor vectors.
            node = (1 << LEVEL) - 1 + parent
            pos = (node * 5 * 8 + head) * 64 + col
            write = eta * tl.load(U + idx * 64 + col)
            tl.store(parts + pos, libdevice.exp(tl.load(LogW + idx * 64 + col)))
            tl.store(parts + pos + 512, write)
            tl.store(parts + pos + 2 * 512, v)
            tl.store(parts + pos + 3 * 512, write + tl.load(Delta + idx * 64 + col))
            tl.store(parts + pos + 4 * 512, pred)
        for j in tl.static_range(8 // SPLITS):
            i = split * (8 // SPLITS) + j
            child = 2 * parent + i // 4
            qhead = (head // 4) * 4 + i % 4
            off = qhead * 4 + head % 4
            query = tl.load(R + (off * (2 << LEVEL) + child) * 64 + row)
            out = tl.sum(updated * query[:, None], axis=0)
            tl.store(Out + (child * 32 + off) * 64 + col, out)


def _mass_features(q: torch.Tensor, logz: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    return torch.cat(
        (
            q.float(),
            logz.float().unsqueeze(-1),
            counts.float().log()[:, None, None].expand(-1, q.size(1), 1),
            torch.ones_like(logz, dtype=torch.float32).unsqueeze(-1),
        ),
        dim=-1,
    )


class MicroHeadDPLR(nn.Module):
    """4x64x64 KV-group shared micro-head DPLR with exact inheritance from 1x64x256 GroupedState.

    Persistent state per layer (for 2 KV groups x 4 micro-heads x 64 x 64 in FP16):
        2 * 4 * 64 * 64 * 2 = 65,536 bytes (room for 31 ranked or 32 raw KV slots).
    """

    def __init__(
        self,
        groups: int = 2,
        heads: int = 8,
        width: int = 256,
        blocks: int = 4,
        rank: int = 64,
        mode: str = "ortho_dplr",
        indep_qk_rank: int = 16,
        dynamic_gate: bool = True,
        gamma_cap: float = 1.0,
        decoupled_gate: bool = False,
        zero_read: bool = False,
        count_free: bool = False,
    ):
        super().__init__()
        if width % blocks != 0:
            raise ValueError(f"width ({width}) must be divisible by blocks ({blocks})")
        self.groups = groups
        self.heads = heads
        self.width = width
        self.blocks = blocks
        self.dv = width // blocks
        self.rank = rank
        self.mode = mode
        self.indep_qk_rank = indep_qk_rank
        self.dynamic_gate = dynamic_gate
        self.gamma_cap = gamma_cap
        self.decoupled_gate = decoupled_gate
        self.zero_read = zero_read
        self.count_free = count_free

        # Inherited GroupedState base parameters
        self.key = nn.Parameter(torch.randn(groups, width, rank) / math.sqrt(width))
        offset = torch.zeros(groups, 1, rank)
        offset[..., 0] = math.sqrt(rank)
        self.offset = nn.Parameter(offset)
        self.query = nn.Parameter(self.key.data.repeat_interleave(heads // groups, 0).clone())
        self.read_bias = nn.Parameter(offset.repeat_interleave(heads // groups, 0).clone())
        self.control = nn.Parameter(torch.zeros(groups, width, 2))
        self.initial = nn.Parameter(torch.tensor([-2.75, -8.0]).expand(groups, 1, 2).clone())
        self.ratio = nn.Parameter(torch.zeros(heads, width + 3))
        self.scale = nn.Parameter(torch.ones(heads))
        self.register_buffer("gain", torch.ones(heads, blocks))

        if mode in ("indep_scalar", "kda", "ortho_dplr"):
            self.ctrl_delta = nn.Parameter(torch.zeros(groups, blocks, width, 2))
            self.init_delta = nn.Parameter(torch.zeros(groups, blocks, 1, 2))

        if mode in ("kda", "ortho_dplr"):
            r_w = 16
            self.w_down = nn.Parameter(torch.randn(groups, blocks, width, r_w) / math.sqrt(width))
            self.w_up = nn.Parameter(torch.zeros(groups, blocks, r_w, rank))
            self.w_bias = nn.Parameter(torch.zeros(groups, blocks, 1, rank))

        if mode == "ortho_dplr":
            r_d = 16
            self.d_down = nn.Parameter(torch.randn(groups, blocks, width, r_d) / math.sqrt(width))
            self.d_up = nn.Parameter(torch.zeros(groups, blocks, r_d, rank))
            self.d_bias = nn.Parameter(torch.zeros(groups, blocks, 1, rank))

        if indep_qk_rank > 0:
            self.k_down = nn.Parameter(
                torch.randn(groups, blocks, width, indep_qk_rank) / math.sqrt(width),
            )
            self.k_up = nn.Parameter(torch.zeros(groups, blocks, indep_qk_rank, rank))
            self.k_bias = nn.Parameter(torch.zeros(groups, blocks, 1, rank))
            self.q_down = nn.Parameter(
                torch.randn(heads, blocks, width, indep_qk_rank) / math.sqrt(width),
            )
            self.q_up = nn.Parameter(torch.zeros(heads, blocks, indep_qk_rank, rank))
            self.q_bias = nn.Parameter(torch.zeros(heads, blocks, 1, rank))

        if dynamic_gate:
            self.rel_q_proj = nn.Parameter(torch.randn(heads, width, 8) / math.sqrt(width))
            self.rel_w = nn.Parameter(torch.zeros(heads, blocks, 15))

        if decoupled_gate:
            self.beta_ratio = nn.Parameter(self.ratio.detach().clone())
            self.beta_scale = nn.Parameter(self.gain.clone())
            if dynamic_gate:
                self.beta_rel_w = nn.Parameter(torch.zeros_like(self.rel_w))

    @classmethod
    def from_grouped_state(cls, src: nn.Module, **kwargs) -> MicroHeadDPLR:
        net = cls(
            groups=src.groups, heads=src.heads, width=src.key.size(1), rank=src.rank, **kwargs,
        )
        with torch.no_grad():
            net.key.copy_(src.key)
            net.offset.copy_(src.offset)
            net.query.copy_(src.query)
            net.read_bias.copy_(src.read_bias)
            net.control.copy_(src.control)
            net.initial.copy_(src.initial)
            net.scale.copy_(src.scale)
            # The grouped mass predictor and its calibrated gain assume a log-count prior.
            if not net.count_free:
                net.ratio.copy_(src.ratio)
                net.gain.copy_(src.gain[:, None].expand(src.heads, net.blocks))
                if net.decoupled_gate:
                    net.beta_ratio.copy_(net.ratio)
                    net.beta_scale.copy_(net.gain)
        return net

    def persistent_bytes(self, state_dtype: torch.dtype = torch.float16) -> int:
        return self.groups * self.blocks * self.rank * self.dv * state_dtype.itemsize

    def writes(
        self, key: torch.Tensor, *, dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        kf = key.to(dtype)
        g_dim, length, _ = kf.shape
        blocks = self.blocks
        k_base = (kf @ self.key.to(dtype) + self.offset.to(dtype)).unsqueeze(1).expand(
            g_dim, blocks, length, self.rank,
        )
        if self.indep_qk_rank > 0:
            k_base = (
                k_base
                + torch.einsum(
                    "gtd,gbdr,gbrk->gbtk", kf, self.k_down.to(dtype), self.k_up.to(dtype),
                )
                + self.k_bias.to(dtype)
            )
        u = F.normalize(k_base, dim=-1)

        ctrl = (kf @ self.control.to(dtype) + self.initial.to(dtype)).unsqueeze(1).expand(
            g_dim, blocks, length, 2,
        )
        if self.mode in ("indep_scalar", "kda", "ortho_dplr"):
            ctrl = (
                ctrl
                + torch.einsum("gtd,gbdo->gbto", kf, self.ctrl_delta.to(dtype))
                + self.init_delta.to(dtype)
            )
        rate_logit, decay_logit = ctrl.unbind(-1)
        eta = rate_logit.sigmoid().unsqueeze(-1)

        if self.mode in ("kda", "ortho_dplr"):
            dw = (
                torch.einsum("gtd,gbdr,gbrk->gbtk", kf, self.w_down.to(dtype), self.w_up.to(dtype))
                + self.w_bias.to(dtype)
            )
            w_logit = decay_logit.unsqueeze(-1) + dw
        else:
            w_logit = decay_logit.unsqueeze(-1).expand(g_dim, blocks, length, self.rank)
        log_w = -F.softplus(w_logit.clamp(-14.0, -3.0))

        delta = None
        if self.mode == "ortho_dplr":
            z = (
                torch.einsum("gtd,gbdr,gbrk->gbtk", kf, self.d_down.to(dtype), self.d_up.to(dtype))
                + self.d_bias.to(dtype)
            )
            z_perp = z - u * (u * z).sum(dim=-1, keepdim=True)
            # The energy bound needs an upper bound on every decay. The paper's
            # archived runs used a slightly smaller cap for the slowest channels.
            gamma = log_w.max(dim=-1, keepdim=True).values.exp().clamp_max(self.gamma_cap)
            dmax = self._delta_bound(gamma, eta)
            delta = dmax * z_perp / torch.sqrt(1.0 + z_perp.square().sum(dim=-1, keepdim=True))

        return (
            u.flatten(0, 1),
            eta.flatten(0, 1),
            log_w.flatten(0, 1),
            None if delta is None else delta.flatten(0, 1),
        )

    @staticmethod
    def _delta_bound(gamma, eta):
        g2 = gamma * gamma
        return ((1.0 - g2) * (1.0 - g2 * (1.0 - eta))).clamp_min(0.0).sqrt() / gamma

    @torch.no_grad()
    def write_diagnostics(
        self, key, *, state=None, dtype=torch.float32,
    ) -> dict[str, float]:
        _, eta, log_w, delta = self.writes(key, dtype=dtype)
        gamma = log_w.amax(-1, keepdim=True).exp()
        dmax = norm = torch.zeros_like(eta)
        if delta is not None:
            dmax = self._delta_bound(gamma.clamp_max(self.gamma_cap), eta)
            norm = delta.norm(dim=-1, keepdim=True)
        result = dict(
            gamma_max=gamma.max().item(), eta_mean=eta.mean().item(),
            dmax_mean=dmax.mean().item(), delta_norm_mean=norm.mean().item(),
            delta_over_eta_mean=(norm / eta.clamp_min(1e-12)).mean().item(),
            delta_over_dmax_mean=(norm / dmax.clamp_min(1e-12)).mean().item(),
        )
        if state is not None:
            result.update(
                state_peak_abs=state.abs().max().item(),
                state_rms=state.float().square().mean().sqrt().item(),
                nonfinite_count=(~state.isfinite()).sum().item(),
            )
        return result

    def reads(self, query: torch.Tensor, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        qf = query.transpose(0, 1).to(dtype)
        heads, nq, _ = qf.shape
        blocks = self.blocks
        q_base = (qf @ self.query.to(dtype) + self.read_bias.to(dtype)).unsqueeze(1).expand(
            heads, blocks, nq, self.rank,
        )
        if self.indep_qk_rank > 0:
            q_base = (
                q_base
                + torch.einsum(
                    "htd,hbdr,hbrk->hbtk", qf, self.q_down.to(dtype), self.q_up.to(dtype),
                )
                + self.q_bias.to(dtype)
            )
        read = F.normalize(q_base, dim=-1) * self.scale.to(dtype)[:, None, None, None]
        return read.unflatten(0, (self.groups, -1)).permute(0, 2, 3, 1, 4)

    def effective_gates(
        self,
        q: torch.Tensor,
        logz: torch.Tensor,
        counts: torch.Tensor,
        read_hbd: torch.Tensor,
        local_hbd: torch.Tensor,
        *,
        readout_mode: str = "learned",
        linear_scale: float = 0.4,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Return the shared gate, or independent shrinkage and read coefficients."""
        if readout_mode not in ("learned", "linear", "zero_read"):
            raise ValueError(f"Unknown readout mode {readout_mode!r}")
        if self.count_free:
            counts = torch.ones_like(counts)
        if counts.ndim == 1:
            features = _mass_features(q, logz, counts)
            log_c = counts.float().clamp_min(1e-6).log()[:, None, None].expand(
                -1, self.heads, self.blocks,
            )
        else:
            rep = self.heads // self.groups
            log_c = counts.float().clamp_min(1e-6).repeat_interleave(rep, dim=1).log()

        def probability(ratio):
            if counts.ndim == 1:
                return (features * ratio).sum(-1).sigmoid().unsqueeze(-1).expand_as(log_c)
            q_part = (
                (q.float() * ratio[:, : self.width]).sum(-1)
                + logz.float() * ratio[:, -3]
                + ratio[:, -1]
            )
            return (q_part.unsqueeze(-1) + ratio[:, -2][None, :, None] * log_c).sigmoid()

        base_p = probability(self.ratio)
        if readout_mode == "linear":
            return linear_scale * base_p

        if self.dynamic_gate:
            q_low = torch.einsum("nhd,hdr->nhr", q.float(), self.rel_q_proj)
            fn = torch.log1p(read_hbd.norm(dim=-1, keepdim=True))
            ln = torch.log1p(local_hbd.norm(dim=-1, keepdim=True))
            dn = torch.log1p((read_hbd - local_hbd).norm(dim=-1, keepdim=True))
            cos = F.cosine_similarity(read_hbd, local_hbd, dim=-1).unsqueeze(-1)
            lz = logz.float()[:, :, None, None].expand_as(fn)
            lc = torch.tanh(log_c.unsqueeze(-1) / 10.0)
            x = torch.cat([
                q_low.unsqueeze(2).expand(-1, -1, self.blocks, -1),
                fn, ln, dn, cos, lz, lc, torch.ones_like(fn),
            ], dim=-1)

            def adjust(gate, weights):
                delta_logit = (x * weights[None]).sum(-1)
                return (torch.logit(gate.clamp(1e-6, 1.0 - 1e-6)) + delta_logit).sigmoid()

        alpha = base_p * self.gain
        if self.dynamic_gate:
            alpha = adjust(alpha, self.rel_w)
        if not self.decoupled_gate:
            return alpha
        beta = probability(self.beta_ratio) * self.beta_scale
        if self.dynamic_gate:
            beta = adjust(beta, self.beta_rel_w)
        if self.zero_read or readout_mode == "zero_read":
            beta = torch.zeros_like(beta)
        return alpha.clamp(0, 1), beta.clamp(0, 1)

    @staticmethod
    def intervene_reads(reads, local, read_intervention, permute_reads=None):
        if read_intervention == "zero":
            reads = torch.zeros_like(reads)
        elif read_intervention == "permute":
            if permute_reads is None or permute_reads.shape != reads.shape:
                raise ValueError("permute_reads must match [token, head, block, channel]")
            donor = F.normalize(permute_reads.to(reads), dim=-1)
            reads = donor * reads.norm(dim=-1, keepdim=True)
        elif read_intervention == "ortho":
            dot = (reads * local).sum(-1, keepdim=True)
            reads = reads - dot / (local.square().sum(-1, keepdim=True) + 1e-12) * local
        elif read_intervention != "none":
            raise ValueError(f"Unknown read intervention {read_intervention!r}")
        return reads

    def blend_reads(
        self, query, logz, counts, reads, local, *, readout_mode="learned", linear_scale=0.4,
        read_intervention="none", permute_reads=None, freeze_gate=True, gate_scale=1.0,
    ):
        """Blend [token, head, block, channel] reads on a fixed layer input.

        With readout_mode="zero_read", freeze_gate=True computes local shrinkage from
        the original reads. Setting it to False recomputes the gate with zero reads.
        Both settings suppress the memory contribution.
        """
        def gates(r):
            if readout_mode == "learned":  # Preserve the five-argument observer interface.
                return self.effective_gates(query, logz, counts, r, local)
            return self.effective_gates(
                query, logz, counts, r, local, readout_mode=readout_mode, linear_scale=linear_scale,
            )

        if freeze_gate:
            gate = gates(reads)
        if readout_mode == "zero_read" or self.zero_read:
            read_intervention = "zero"
        reads = self.intervene_reads(reads, local, read_intervention, permute_reads)
        if not freeze_gate:
            gate = gates(reads)
        if isinstance(gate, tuple):
            alpha, beta = ((g * gate_scale).clamp(0, 1).unsqueeze(-1) for g in gate)
            return ((1 - alpha) * local + beta * reads).flatten(2)
        if gate_scale != 1.0:
            gate = gate * gate_scale
        return (local + gate.unsqueeze(-1) * (reads - local)).flatten(2)

    def parallel_blend(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        query: torch.Tensor,
        logz: torch.Tensor,
        local: torch.Tensor,
        *,
        chunk: int = 32,
        s_batch: int | None = 32,
        clamp_counts: int | None = None,
        readout_mode: str = "learned",
        linear_scale: float = 0.4,
        read_intervention: str = "none",
        permute_reads: torch.Tensor | None = None,
        freeze_gate: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact causal full-sequence readout and residual blend."""
        u, eta, log_w, delta = self.writes(key)
        v_blocks = value.float().unflatten(-1, (self.blocks, self.dv)).transpose(1, 2).flatten(0, 1)
        r = self.reads(query).flatten(0, 1)
        raw, state = chunk_dplr_parallel_reads(
            u, v_blocks, eta, log_w, r, delta, chunk=chunk, s_batch=s_batch,
        )
        reads_hbd = raw.unflatten(0, (self.groups, self.blocks)).permute(
            2, 0, 3, 1, 4,
        ).flatten(1, 2)
        local_hbd = local.float().unflatten(-1, (self.blocks, self.dv))
        counts = torch.arange(1, len(query) + 1, device=u.device)
        if clamp_counts is not None:
            counts = counts.clamp_max(clamp_counts)
        blended = self.blend_reads(
            query, logz, counts, reads_hbd, local_hbd, readout_mode=readout_mode,
            linear_scale=linear_scale, read_intervention=read_intervention,
            permute_reads=permute_reads, freeze_gate=freeze_gate,
        )
        return blended, state

    @torch.no_grad()
    def sequential_reads(
        self, key, value, query, *, state_dtype=torch.float16, count_mode="raw", use_triton=None,
        initial_state=None, initial_count=None,
    ):
        """Return block reads, rounded state and uncapped counts for replay or cached decode."""
        if count_mode not in _COUNT_MODES:
            raise ValueError(f"Unsupported count_mode {count_mode!r}; expected {_COUNT_MODES}")
        u, eta, log_w, delta = self.writes(key)
        r = self.reads(query)
        h_tot, length, dk = u.shape
        dv = self.dv
        reads_out = torch.empty(
            length, self.heads, self.blocks, dv, dtype=torch.float32, device=u.device,
        )
        track_neff = count_mode != "raw"
        n_eff = reads_out.new_empty(length, h_tot) if track_neff else None
        if (
            initial_state is None and initial_count is None
            and use_triton is not False and triton is not None and u.is_cuda and length > 0
            and state_dtype in (torch.float16, torch.bfloat16, torch.float32)
            and all(0 < d <= 128 and d & (d - 1) == 0 for d in (dk, dv))
            and torch.Tensor.to is _ORIG_TENSOR_TO  # Preserve per-write observers.
        ):
            state = torch.empty(h_tot, dk, dv, dtype=state_dtype, device=u.device)
            bv = min(dv, 4)
            with torch.cuda.device(u.device):
                _sequential_reads_kernel[(dv // bv, h_tot)](
                    u.contiguous(), value, eta.contiguous(), log_w.contiguous(),
                    None if delta is None else delta.contiguous(),
                    r.permute(0, 3, 1, 2, 4).contiguous(), reads_out, state, n_eff,
                    length, *value.stride(), self.blocks, self.heads // self.groups, dk, dv, bv,
                    COUNT_MODE=2 if count_mode == "neff_eta" else int(track_neff),
                    # Keep multiply/add rounding separate in the state update, as in PyTorch.
                    num_warps=max(1, dk // 32), enable_fp_fusion=False,
                )
        else:
            v_blocks = value.float().unflatten(-1, (self.blocks, dv)).transpose(1, 2).flatten(0, 1)
            state = initial_state
            if state is None:
                state = torch.zeros(h_tot, dk, dv, dtype=state_dtype, device=u.device)
            if track_neff:
                w_bar = (u.square() * log_w.exp()).sum(dim=-1)  # [h_tot, length]
                inc = (
                    eta.squeeze(-1)
                    if count_mode == "neff_eta"
                    else torch.ones_like(w_bar)
                )
                n_cur = (reads_out.new_zeros(h_tot) if initial_count is None
                         else initial_count.flatten())
            for t in range(length):
                w_t = log_w[:, t].exp().unsqueeze(-1)
                decayed = w_t * state.float()
                u_t = u[:, t]
                v_t = v_blocks[:, t]
                eta_t = eta[:, t]
                pred = (u_t.unsqueeze(1) @ decayed).squeeze(1)
                a_t = eta_t * u_t if delta is None else eta_t * u_t + delta[:, t]
                nxt = (
                    decayed + (eta_t * u_t).unsqueeze(-1) * v_t.unsqueeze(1)
                    - a_t.unsqueeze(-1) * pred.unsqueeze(1)
                )
                state = nxt.to(state_dtype)
                st_gb = state.float().unflatten(0, (self.groups, self.blocks))
                reads_out[t] = (r[:, :, t] @ st_gb).transpose(1, 2).flatten(0, 1)
                if track_neff:
                    n_cur = w_bar[:, t] * n_cur + inc[:, t]
                    n_eff[t] = n_cur
        if track_neff:
            counts = n_eff.unflatten(1, (self.groups, self.blocks))
        else:
            counts = torch.arange(1, length + 1, device=u.device)
            if initial_count is not None:
                counts = counts + initial_count
        return reads_out, state, counts

    @staticmethod
    def format_counts(
        counts: torch.Tensor, *, count_mode: str = "raw", clamp_counts: int | None = None,
    ) -> torch.Tensor:
        if count_mode == "neff_unit_groupmean" and counts.ndim == 3:
            counts = counts.mean(dim=-1, keepdim=True).expand_as(counts)
        if clamp_counts is not None:
            counts = counts.clamp_max(clamp_counts)
        return counts

    @torch.no_grad()
    def sequential_blend(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        query: torch.Tensor,
        logz: torch.Tensor,
        local: torch.Tensor,
        *,
        state_dtype: torch.dtype = torch.float16,
        clamp_counts: int | None = None,
        count_mode: str = "raw",
        gate_scale: float = 1.0,
        use_triton: bool | None = None,
        readout_mode: str = "learned",
        linear_scale: float = 0.4,
        read_intervention: str = "none",
        permute_reads: torch.Tensor | None = None,
        freeze_gate: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Round the persistent state before every read and subsequent write.

        Use Triton on supported CUDA inputs unless ``use_triton=False`` requests the reference.
        """
        reads_out, state, counts = self.sequential_reads(
            key, value, query, state_dtype=state_dtype, count_mode=count_mode,
            use_triton=use_triton,
        )
        local_hbd = local.float().unflatten(-1, (self.blocks, self.dv))
        counts = self.format_counts(counts, count_mode=count_mode, clamp_counts=clamp_counts)
        blended = self.blend_reads(
            query, logz, counts, reads_out, local_hbd, readout_mode=readout_mode,
            linear_scale=linear_scale, read_intervention=read_intervention,
            permute_reads=permute_reads, freeze_gate=freeze_gate, gate_scale=gate_scale,
        )
        return blended, state


class BinaryDPLRJournal:
    """Bounded speculative reads for Qwen's 2-group, 8-head ortho_dplr draft.

    Sibling queries share one write. Retain a record only if a later level can
    replay the write. The last level reads it directly. The caller owns the committed FP16
    state and must leave it unchanged until this speculative tree is discarded.
    Use reset() to reuse the factor buffer after accepting or rejecting a path.
    """

    def __init__(self, net: MicroHeadDPLR, root: torch.Tensor, levels: int):
        if (net.groups, net.heads, net.blocks, net.rank, net.dv) != (2, 8, 4, 64, 64):
            raise ValueError("expected 2 groups, 8 heads and four 64x64 blocks per group")
        if net.mode != "ortho_dplr":
            raise ValueError("expected an ortho_dplr draft")
        if not 1 <= levels <= 6:
            raise ValueError("expected 1 to 6 binary write levels")
        self.net = net
        self.levels = levels
        records = (1 << (levels - 1)) - 1
        self.parts = net.key.new_empty((records, 5, 8, 64), dtype=torch.float32)
        self.reset(root)

    def reset(self, root: torch.Tensor):
        if (root.shape != (8, 64, 64) or root.dtype != torch.float16
                or not root.is_contiguous() or root.device != self.parts.device):
            raise ValueError("expected a contiguous FP16 [8, 64, 64] root on the draft device")
        self.root = root
        self.level = 0

    @torch.no_grad()
    def advance(self, key: torch.Tensor, value: torch.Tensor, query: torch.Tensor):
        """Consume [2, P, 256] evictions and [2*P, 8, 256] queries in sibling order.

        Return [2*P, 8, 4, 64] reads in the layout consumed by blend_reads.
        The CUDA kernels never store the reconstructed child state in global memory.
        """
        n = 1 << self.level
        if self.level >= self.levels:
            raise ValueError("draft journal capacity exceeded")
        if key.shape != (2, n, 256) or value.shape != key.shape or query.shape != (2 * n, 8, 256):
            raise ValueError(f"expected one eviction per parent and two queries for {n} parents")
        if any(x.device != self.root.device for x in (key, value, query)):
            raise ValueError("all draft inputs must be on the root device")
        u, eta, log_w, delta = self.net.writes(key)
        r = self.net.reads(query)
        if triton is not None and self.root.is_cuda:
            out = self.parts.new_empty(2 * n, 8, 4, 64)
            # Split the eight queries across more programs on narrow frontiers.
            # Once there are four parents, each tile handles both siblings.
            splits = max(1, 4 // n)
            with torch.cuda.device(self.root.device):
                _draft_update_read[(8, 8, n * splits)](
                    self.root, self.parts, u.contiguous(), eta.contiguous(), log_w.contiguous(),
                    delta.contiguous(), value, r.permute(0, 3, 1, 2, 4).contiguous(),
                    out, *value.stride(), self.level, self.level + 1 == self.levels, splits, 8,
                    num_warps=2, enable_fp_fusion=False,
                )
        else:
            v = value.transpose(0, 1).contiguous().view(n, 8, 64)
            out = self._reference(u, eta, log_w.exp(), delta, v, r)
        self.level += 1
        return out

    def _reference(self, u, eta, w, delta, v, r):
        # Portable oracle. Only the CUDA path avoids dense temporary states.
        n = len(v)
        state = self.root[None]
        for i in range(self.level):
            factors = self.parts[2**i - 1 : 2**(i + 1) - 1]
            decay, write, value, erase, pred = factors.unbind(1)
            state = (state.float() * decay[..., None] + write[..., None] * value[..., None, :]
                     - erase[..., None] * pred[..., None, :]).half().repeat_interleave(2, dim=0)
        u, eta, w, delta = (x.transpose(0, 1) for x in (u, eta, w, delta))
        decayed = w[..., None] * state.float()
        pred = (u.unsqueeze(-2) @ decayed).squeeze(-2)
        write = eta * u
        erase = write + delta
        if self.level + 1 < self.levels:
            factors = self.parts[n - 1 : 2 * n - 1]
            for dst, src in zip(factors.unbind(1), (w, write, v, erase, pred), strict=True):
                dst.copy_(src)
        state = (decayed + write[..., None] * v.float()[..., None, :]
                 - erase[..., None] * pred[..., None, :]).half()
        queries = r.permute(2, 0, 1, 3, 4).reshape(n, 2, 2, 4, 4, 64)
        reads = queries @ state.float().view(n, 1, 2, 4, 64, 64)
        return reads.transpose(-3, -2).reshape(2 * n, 8, 4, 64)


class LESSPositiveState(nn.Module):
    """LESS-style positive-kernel recurrent baseline (Dong et al., ICML 2024).

    Maintains per-KV-group additive positive state ``H_t = sum_i phi_k(k_i) v_i^T`` (FP16) and
    normalizer ``z_t = sum_i phi_k(k_i)`` (FP32) with shared-normalizer blending against the
    retained exact cache ``(L_t, log Z_loc)``:
        ``Z_far(q) = exp(tau_h) * <phi_q(q), z_t>``
        ``B_t(q) = (<phi_q(q), H_t>) / (<phi_q(q), z_t> + eps)``
        ``Y_t = L_t + (Z_far / (Z_loc + Z_far)) * (B_t - L_t)``

    With ``rank = 62`` on 2 KV groups and ``width = 256``:
        FP16 ``H`` = 2 * 62 * 256 * 2 = 63,488 B; FP32 ``z`` = 2 * 62 * 4 = 496 B;
        total target persistent state = 63,984 B <= 65,536 B.
    """

    def __init__(self, groups: int = 2, heads: int = 8, width: int = 256, rank: int = 62):
        super().__init__()
        self.groups = groups
        self.heads = heads
        self.width = width
        self.rank = rank
        proj = torch.randn(groups, width, rank) / math.sqrt(width)
        self.key_proj = nn.Parameter(proj)
        self.key_bias = nn.Parameter(torch.zeros(groups, 1, rank))
        self.query_proj = nn.Parameter(proj.repeat_interleave(heads // groups, 0).clone())
        self.query_bias = nn.Parameter(torch.zeros(heads, 1, rank))
        self.log_scale = nn.Parameter(torch.zeros(heads))
        self.logit_bias = nn.Parameter(torch.full((heads,), -2.0))

    def persistent_bytes(self, state_dtype: torch.dtype = torch.float16) -> int:
        return self.groups * self.rank * (self.width * state_dtype.itemsize + 4)

    def key_features(self, key: torch.Tensor) -> torch.Tensor:
        return F.softplus(key.float() @ self.key_proj + self.key_bias) + 1e-4

    def query_features(self, query: torch.Tensor) -> torch.Tensor:
        qf = query.transpose(0, 1).float()
        phi = F.softplus(qf @ self.query_proj + self.query_bias) + 1e-4
        return phi.unflatten(0, (self.groups, -1)).transpose(1, 2)  # [G, Nq, H/G, rank]

    def parallel_blend(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        query: torch.Tensor,
        logz: torch.Tensor,
        local: torch.Tensor,
        *,
        q_indices: torch.Tensor | None = None,
        clamp_counts: int | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Exact causal cumulative sum scan for positive additive memory."""
        phi_k = self.key_features(key)  # [G, T, rank]
        phi_q = self.query_features(query)  # [G, Nq, H/G, rank]
        vf = value.float()  # [G, T, D]
        z_cum = phi_k.cumsum(dim=1)  # [G, T, rank]
        if q_indices is not None:
            # Chunk-boundary evaluation for fast layerwise fitting
            h_cum = torch.einsum("gtr,gtd->gtrd", phi_k, vf).cumsum(dim=1)
            h_sel = h_cum[:, q_indices]
            z_sel = z_cum[:, q_indices]
            num = torch.einsum("gnqr,gnrd->gnqd", phi_q, h_sel)
            den = torch.einsum("gnqr,gnr->gnq", phi_q, z_sel).clamp_min(1e-6)
            final_h, final_z = h_cum[:, -1], z_cum[:, -1]
        else:
            # Memory-safe chunked causal readout (O(chunk) temporary memory, works at 32K!)
            g_dim, length, rank = phi_k.shape
            dv = vf.size(-1)
            chunk = 64
            h_state = phi_k.new_zeros(g_dim, rank, dv)
            nums = []
            dens = []
            for t0 in range(0, length, chunk):
                t1 = min(length, t0 + chunk)
                pk = phi_k[:, t0:t1]
                vk = vf[:, t0:t1]
                pq = phi_q[:, t0:t1]
                # Contribution from entering state + intra-chunk causal dot products
                num_enter = torch.einsum("gtqr,grd->gtqd", pq, h_state)
                w = torch.einsum("gtqr,gsr->gtqs", pq, pk)
                mask = torch.ones(t1 - t0, t1 - t0, dtype=torch.bool, device=pk.device).tril(0)
                w = w.masked_fill(~mask[None, :, None, :], 0.0)
                num_intra = torch.einsum("gtqs,gsd->gtqd", w, vk)
                nums.append(num_enter + num_intra)
                dens.append(torch.einsum("gtqr,gtr->gtq", pq, z_cum[:, t0:t1]).clamp_min(1e-6))
                h_state = h_state + torch.einsum("gtr,gtd->grd", pk, vk)
            num = torch.cat(nums, dim=1)
            den = torch.cat(dens, dim=1)
            final_h, final_z = h_state, z_cum[:, -1]

        read = (num / den.unsqueeze(-1)).transpose(0, 1).flatten(1, 2)  # [Nq, H, D]
        den_nh = den.transpose(0, 1).flatten(1, 2)  # [Nq, H]
        if clamp_counts is not None:
            # Optionally cap effective count growth at training horizon if requested
            t_idx = (
                (q_indices + 1).float()
                if q_indices is not None
                else torch.arange(1, len(query) + 1, device=key.device, dtype=torch.float32)
            )
            scale_cap = (t_idx.clamp_max(float(clamp_counts)) / t_idx)[:, None]
            den_eff = den_nh * scale_cap
        else:
            den_eff = den_nh
        # Shared-normalizer far mass: sigmoid(log_scale + log(den_eff) - logz_loc + logit_bias)
        log_z_far = (
            self.log_scale[None, :] + den_eff.clamp_min(1e-6).log() + self.logit_bias[None, :]
        )
        mass = torch.sigmoid(log_z_far - logz.float())
        blended = torch.lerp(local.float(), read, mass[..., None])
        return blended, (final_h, final_z)

    @torch.no_grad()
    def sequential_blend(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        query: torch.Tensor,
        logz: torch.Tensor,
        local: torch.Tensor,
        *,
        state_dtype: torch.dtype = torch.float16,
        clamp_counts: int | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Token-by-token deployment with FP16 H state and FP32 z normalizer."""
        phi_k = self.key_features(key)
        phi_q = self.query_features(query)
        vf = value.float()
        g_dim, length, rank = phi_k.shape
        dv = vf.size(-1)
        h_state = torch.zeros(g_dim, rank, dv, dtype=state_dtype, device=key.device)
        z_state = torch.zeros(g_dim, rank, dtype=torch.float32, device=key.device)
        reads = torch.empty(length, self.heads, dv, dtype=torch.float32, device=key.device)
        dens = torch.empty(length, self.heads, dtype=torch.float32, device=key.device)
        for t in range(length):
            pk = phi_k[:, t]
            h_state = (h_state.float() + pk.unsqueeze(-1) * vf[:, t].unsqueeze(1)).to(state_dtype)
            z_state = z_state + pk
            pq = phi_q[:, t]
            den = (pq @ z_state.unsqueeze(-1)).squeeze(-1).clamp_min(1e-6)
            num = pq @ h_state.float()
            reads[t] = (num / den.unsqueeze(-1)).flatten(0, 1)
            dens[t] = den.flatten(0, 1)
        if clamp_counts is not None:
            counts = torch.arange(1, length + 1, device=key.device, dtype=torch.float32)
            dens = dens * (counts.clamp_max(clamp_counts) / counts)[:, None]
        log_z_far = self.log_scale[None, :] + dens.clamp_min(1e-6).log() + self.logit_bias[None, :]
        mass = torch.sigmoid(log_z_far - logz.float())
        blended = torch.lerp(local.float(), reads, mass[..., None])
        return blended, (h_state, z_state)
