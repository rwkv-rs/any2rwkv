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
            net.ratio.copy_(src.ratio)
            net.scale.copy_(src.scale)
            net.gain.copy_(src.gain[:, None].expand(src.heads, net.blocks))
        return net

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
            g2 = gamma * gamma
            dmax = (((1.0 - g2) * (1.0 - g2 * (1.0 - eta))).clamp_min(0.0).sqrt()) / gamma
            delta = dmax * z_perp / torch.sqrt(1.0 + z_perp.square().sum(dim=-1, keepdim=True))

        return (
            u.flatten(0, 1),
            eta.flatten(0, 1),
            log_w.flatten(0, 1),
            None if delta is None else delta.flatten(0, 1),
        )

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
    ) -> torch.Tensor:
        if counts.ndim == 1:
            base_p = (_mass_features(q, logz, counts) * self.ratio).sum(-1).sigmoid()
            gate = base_p.unsqueeze(-1) * self.gain[None, :, :]
            log_c = counts.float().clamp_min(1e-6).log()[:, None, None, None].expand(
                q.size(0), self.heads, self.blocks, 1,
            )
        else:
            # Per-block effective counts [N, groups, blocks] -> [N, heads, blocks]
            rep = self.heads // self.groups
            c_hb = counts.float().clamp_min(1e-6).repeat_interleave(rep, dim=1)
            log_c_hb = c_hb.log()
            q_part = (
                (q.float() * self.ratio[:, : self.width]).sum(-1)
                + logz.float() * self.ratio[:, -3]
                + self.ratio[:, -1]
            )
            base_p = (q_part.unsqueeze(-1) + self.ratio[:, -2][None, :, None] * log_c_hb).sigmoid()
            gate = base_p * self.gain[None, :, :]
            log_c = log_c_hb.unsqueeze(-1)
        if not self.dynamic_gate:
            return gate
        q_low = (
            torch.einsum("nhd,hdr->nhr", q.float(), self.rel_q_proj)
            .unsqueeze(2)
            .expand(-1, -1, self.blocks, -1)
        )
        fn = torch.log1p(read_hbd.norm(dim=-1, keepdim=True))
        ln = torch.log1p(local_hbd.norm(dim=-1, keepdim=True))
        dn = torch.log1p((read_hbd - local_hbd).norm(dim=-1, keepdim=True))
        cos = F.cosine_similarity(read_hbd, local_hbd, dim=-1).unsqueeze(-1)
        lz = logz.float()[:, :, None, None].expand(-1, -1, self.blocks, 1)
        lc = torch.tanh(log_c / 10.0)
        ones = torch.ones_like(fn)
        x = torch.cat([q_low, fn, ln, dn, cos, lz, lc, ones], dim=-1)
        delta_logit = (x * self.rel_w[None]).sum(-1)
        base_logit = torch.logit(gate.clamp(1e-6, 1.0 - 1e-6))
        return (base_logit + delta_logit).sigmoid()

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
        gate = self.effective_gates(query, logz, counts, reads_hbd, local_hbd)
        blended = (local_hbd + gate.unsqueeze(-1) * (reads_hbd - local_hbd)).flatten(2)
        return blended, state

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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Round the persistent state before every read and subsequent write.

        Use Triton on supported CUDA inputs unless ``use_triton=False`` requests the reference.
        """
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
            use_triton is not False and triton is not None and u.is_cuda and length > 0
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
            state = torch.zeros(h_tot, dk, dv, dtype=state_dtype, device=u.device)
            if track_neff:
                w_bar = (u.square() * log_w.exp()).sum(dim=-1)  # [h_tot, length]
                inc = (
                    eta.squeeze(-1)
                    if count_mode == "neff_eta"
                    else torch.ones_like(w_bar)
                )
                n_cur = torch.zeros(h_tot, dtype=torch.float32, device=u.device)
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
        local_hbd = local.float().unflatten(-1, (self.blocks, dv))
        if track_neff:
            counts = n_eff.unflatten(1, (self.groups, self.blocks))
            if count_mode == "neff_unit_groupmean":
                counts = counts.mean(dim=-1, keepdim=True).expand_as(counts)
        else:
            counts = torch.arange(1, length + 1, device=u.device)
        if clamp_counts is not None:
            counts = counts.clamp_max(clamp_counts)
        gate = self.effective_gates(query, logz, counts, reads_out, local_hbd)
        if gate_scale != 1.0:
            gate = gate * gate_scale
        blended = (local_hbd + gate.unsqueeze(-1) * (reads_out - local_hbd)).flatten(2)
        return blended, state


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
        elem = torch.tensor([], dtype=state_dtype).element_size()
        return self.groups * self.rank * self.width * elem + self.groups * self.rank * 4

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
