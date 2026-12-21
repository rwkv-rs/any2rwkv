"""KV-group shared micro-head orthogonal-erase DPLR and byte-matched LESS positive baselines."""

import math

import tilelang
import tilelang.language as T
import torch
import torch.nn.functional as F
from torch import nn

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


def _pad_rows(x, dim=0, value=0):
    """Keep short projections and reductions on the same FP32 path across batch sizes.

    A single vector can select GEMV instead of GEMM, and very few output rows
    change the CUDA reduction tree. On CPU a scalar sigmoid tail can round
    differently from the vectorized path at an arbitrary slab boundary.
    """
    rows = x.size(dim)
    pad = -rows % 32 if rows < 32 or x.device.type == "cpu" else 0
    if pad:
        return F.pad(x, (0, 0) * (x.ndim - dim - 1) + (0, pad), value=value)
    return x


def _key_dot(vector, matrix):
    """Use a fixed FP32 reduction tree across batch sizes and value tiles."""
    if vector.size(-1) not in (64, 128, 256):
        return (vector.unsqueeze(-2) @ matrix).squeeze(-2)
    vector = vector.unsqueeze(-1)
    partial = vector[..., ::4, :] * matrix[..., ::4, :]
    for j in range(1, 4):
        partial = torch.addcmul(partial, vector[..., j::4, :], matrix[..., j::4, :])
    while partial.size(-2) > 1:
        lo, hi = partial.chunk(2, dim=-2)
        partial = lo + hi
    return partial.squeeze(-2)


@tilelang.jit(
    pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False},
    compile_flags=["--fmad=false"],
)
def _recurrent_kernel(groups, blocks, queries, dk, dv, value_dtype, state_dtype,
                      initial_dtype, has_delta, count_mode, masked=False):
    batch, length, rows = T.dynamic("batch, length, rows")
    heads = groups * blocks
    # A lane computes four contiguous keys of the CUDA batched GEMV. At dk=256
    # add the two warp-sized sets of partials before the shuffle tree.
    lanes = min(32, dk // 4)
    parts = dk // (4 * lanes)
    columns = 4
    count_width = 1 if count_mode == "raw" else heads
    count_dtype = "int64" if count_mode == "raw" else "float32"

    @T.prim_func
    def kernel(
        U: T.Tensor((heads, rows, dk), "float32"),
        V: T.Tensor((batch, groups, length, blocks, dv), value_dtype),
        Eta: T.Tensor((heads, rows), "float32"),
        LogW: T.Tensor((heads, rows, dk), "float32"),
        Delta: T.Tensor((heads if has_delta else 0, rows, dk), "float32"),
        R: T.Tensor((groups, queries, blocks, rows, dk), "float32"),
        Initial: T.Tensor((batch if initial_dtype else 0, heads, dk, dv),
                          initial_dtype or state_dtype),
        Count: T.Tensor((batch, count_width), count_dtype),
        Valid: T.Tensor((batch if masked else 0, length), "bool"),
        Reads: T.Tensor((batch, length, groups, queries, blocks, dv), "float32"),
        State: T.Tensor((batch, heads, dk, dv), state_dtype),
        Counts: T.Tensor((batch, length, count_width), count_dtype),
    ):
        with T.Kernel(dv // columns, heads, batch, threads=lanes * columns) as (tile, h, b):
            tid = T.get_thread_binding()
            lane = tid % lanes
            col = tile * columns + tid // lanes
            group, block = h // blocks, h % blocks
            state = T.alloc_local((parts, 4), "float32")
            u = T.alloc_local((parts, 4), "float32")
            pred = T.alloc_var("float32")
            read = T.alloc_var("float32")
            weight = T.alloc_var("float32")
            count = T.alloc_var("float32")
            if masked and count_mode == "raw":
                written = T.alloc_var("int64", init=0)
            if count_mode != "raw":
                count = Count[b, h]
            for ij in T.unroll(parts * 4):
                p, j = ij // 4, ij % 4
                k = (p * lanes + lane) * 4 + j
                if initial_dtype is not None:
                    state[p, j] = T.cast(Initial[b, h, k, col], "float32")
                else:
                    state[p, j] = 0.0
            for t in T.serial(length):
                row = b * length + t
                eta = Eta[h, row]
                if masked:
                    eta = T.if_then_else(Valid[b, t], eta, 0.0)
                value = T.cast(V[b, group, t, block, col], "float32")
                pred = 0.0
                weight = 0.0
                for p in T.unroll(parts):
                    partial = T.alloc_var("float32", init=0.0)
                    mass = T.alloc_var("float32", init=0.0)
                    for j in T.unroll(4):
                        k = (p * lanes + lane) * 4 + j
                        u[p, j] = U[h, row, k]
                        w = T.exp(LogW[h, row, k])
                        if masked:
                            w = T.if_then_else(Valid[b, t], w, 1.0)
                        state[p, j] *= w
                        partial = T.fma(u[p, j], state[p, j], partial)
                        if count_mode != "raw":
                            mass = T.fma(u[p, j] * u[p, j], w, mass)
                    pred += partial
                    weight += mass
                for i in T.unroll(lanes.bit_length() - 1):
                    pred += T.shfl_xor(pred, lanes >> (i + 1))

                for ij in T.unroll(parts * 4):
                    p, j = ij // 4, ij % 4
                    k = (p * lanes + lane) * 4 + j
                    key = eta * u[p, j]
                    erase = key + Delta[h, row, k] if has_delta else key
                    if masked and has_delta:
                        erase = T.if_then_else(Valid[b, t], erase, 0.0)
                    updated = state[p, j] + key * value - erase * pred
                    if masked:
                        updated = T.if_then_else(Valid[b, t], updated, state[p, j])
                    # Round on every write, before both readout and the next decay.
                    state[p, j] = T.cast(T.cast(updated, state_dtype), "float32")
                for q in T.unroll(queries):
                    read = 0.0
                    for p in T.unroll(parts):
                        dot = T.alloc_var("float32", init=0.0)
                        for j in T.unroll(4):
                            k = (p * lanes + lane) * 4 + j
                            dot = T.fma(R[group, q, block, row, k], state[p, j], dot)
                        read += dot
                    for i in T.unroll(lanes.bit_length() - 1):
                        read += T.shfl_xor(read, lanes >> (i + 1))
                    if lane == 0:
                        Reads[b, t, group, q, block, col] = read

                if count_mode == "raw":
                    if tile == 0 and tid == 0 and h == 0:
                        if masked:
                            written += T.cast(Valid[b, t], "int64")
                            Counts[b, t, 0] = Count[b, 0] + written
                        else:
                            Counts[b, t, 0] = Count[b, 0] + t + 1
                elif tile == 0:
                    for i in T.unroll(lanes.bit_length() - 1):
                        weight += T.shfl_xor(weight, lanes >> (i + 1))
                    updated_count = weight * count + (eta if count_mode == "neff_eta" else 1.0)
                    count = (T.if_then_else(Valid[b, t], updated_count, count)
                             if masked else updated_count)
                    if tid == 0:
                        Counts[b, t, h] = count
            for ij in T.unroll(parts * 4):
                p, j = ij // 4, ij % 4
                k = (p * lanes + lane) * 4 + j
                State[b, h, k, col] = T.cast(state[p, j], state_dtype)

    return kernel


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
        ortho_read: bool = False,
        alpha_local_only: bool = False,
        w_logit_max: float = -3.0,
        multiscale_decay: bool = False,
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
        self.ortho_read = ortho_read
        self.alpha_local_only = alpha_local_only
        self.w_logit_max = w_logit_max
        self.multiscale_decay = multiscale_decay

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
        if decoupled_gate:
            self.gain = nn.Parameter(torch.ones(heads, blocks))
        else:
            self.register_buffer("gain", torch.ones(heads, blocks))

        if mode in ("indep_scalar", "kda", "ortho_dplr", "dir_dplr"):
            self.ctrl_delta = nn.Parameter(torch.zeros(groups, blocks, width, 2))
            self.init_delta = nn.Parameter(torch.zeros(groups, blocks, 1, 2))

        if mode in ("kda", "ortho_dplr", "dir_dplr"):
            r_w = 16
            self.w_down = nn.Parameter(torch.randn(groups, blocks, width, r_w) / math.sqrt(width))
            self.w_up = nn.Parameter(torch.zeros(groups, blocks, r_w, rank))
            w_bias = torch.zeros(groups, blocks, 1, rank)
            if multiscale_decay:
                # Spread initial decay logits log-uniformly across fast (w~0.85) to slow (w~0.9997)
                # relative to the base decay_logit (~-8.0), breaking the flat-decay trap.
                spread = torch.linspace(0.0, max(0.0, w_logit_max + 8.0), rank)
                w_bias = spread.view(1, 1, 1, rank).expand(groups, blocks, 1, rank).clone()
            self.w_bias = nn.Parameter(w_bias)

        if mode in ("ortho_dplr", "dir_dplr"):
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
    def from_grouped_state(cls, src: nn.Module, **kwargs) -> "MicroHeadDPLR":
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
        if self.mode in ("indep_scalar", "kda", "ortho_dplr", "dir_dplr"):
            ctrl = (
                ctrl
                + torch.einsum("gtd,gbdo->gbto", kf, self.ctrl_delta.to(dtype))
                + self.init_delta.to(dtype)
            )
        rate_logit, decay_logit = ctrl.unbind(-1)
        eta = rate_logit.sigmoid().unsqueeze(-1)

        if self.mode in ("kda", "ortho_dplr", "dir_dplr"):
            dw = (
                torch.einsum("gtd,gbdr,gbrk->gbtk", kf, self.w_down.to(dtype), self.w_up.to(dtype))
                + self.w_bias.to(dtype)
            )
            w_logit = decay_logit.unsqueeze(-1) + dw
        else:
            w_logit = decay_logit.unsqueeze(-1).expand(g_dim, blocks, length, self.rank)
        log_w = -F.softplus(w_logit.clamp(-14.0, self.w_logit_max))

        delta = None
        if self.mode in ("ortho_dplr", "dir_dplr"):
            z = (
                torch.einsum("gtd,gbdr,gbrk->gbtk", kf, self.d_down.to(dtype), self.d_up.to(dtype))
                + self.d_bias.to(dtype)
            )
            z_perp = z - u * (u * z).sum(dim=-1, keepdim=True)
            z_sq = z_perp.square().sum(dim=-1, keepdim=True)
            if self.mode == "dir_dplr":
                z_norm = z_sq.clamp_min(1e-24).sqrt()
                z_unit = torch.where(z_sq > 1e-24, z_perp / z_norm, torch.zeros_like(z_perp))
                w_eff = log_w.exp().clamp_max(self.gamma_cap)
                smax = self._directional_delta_bound(w_eff, u, z_unit, eta)
                delta = smax * z_perp / torch.sqrt(1.0 + z_sq)
            else:
                # The energy bound needs an upper bound on every decay. The paper's
                # archived runs used a slightly smaller cap for the slowest channels.
                gamma = log_w.max(dim=-1, keepdim=True).values.exp().clamp_max(self.gamma_cap)
                dmax = self._delta_bound(gamma, eta)
                delta = dmax * z_perp / torch.sqrt(1.0 + z_sq)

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

    @staticmethod
    def _directional_delta_bound(w, u, z_unit, eta):
        """Exact O(d) directional energy bound s_max(D, u, z, eta) verified in Lean 4."""
        w_safe = w.clamp(1e-6, 1.0 - 1e-7)
        w2 = w_safe * w_safe
        h_inv = w2 / (1.0 - w2).clamp_min(1e-7)
        a = (u * u * h_inv).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        b = (u * z_unit * h_inv).sum(dim=-1, keepdim=True)
        c = (z_unit * z_unit * h_inv).sum(dim=-1, keepdim=True)
        A = eta + 1.0 / a
        B = b / a
        C = (1.0 + c - (b * b) / a).clamp_min(1.0)
        return (B + (B * B + A * C).clamp_min(0.0).sqrt()) / C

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
        n = len(q)
        if 0 < n < 32 or (q.device.type == "cpu" and n % 32):
            q, logz = _pad_rows(q), _pad_rows(logz)
            counts = _pad_rows(counts, value=1)
            read_hbd, local_hbd = _pad_rows(read_hbd), _pad_rows(local_hbd)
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
            return linear_scale * base_p[:n]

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

            def adjust(gate, weights, feat=x):
                delta_logit = (feat * weights[None]).sum(-1)
                return (torch.logit(gate.clamp(1e-6, 1.0 - 1e-6)) + delta_logit).sigmoid()

        alpha = base_p * self.gain
        if self.dynamic_gate:
            if self.alpha_local_only:
                zero_col = torch.zeros_like(fn)
                x_alpha = torch.cat([
                    q_low.unsqueeze(2).expand(-1, -1, self.blocks, -1),
                    zero_col, ln, zero_col, zero_col, lz, lc, torch.ones_like(fn),
                ], dim=-1)
                alpha = adjust(alpha, self.rel_w, x_alpha)
            else:
                alpha = adjust(alpha, self.rel_w, x)
        if not self.decoupled_gate:
            return alpha[:n]
        beta = probability(self.beta_ratio) * self.beta_scale
        if self.dynamic_gate:
            beta = adjust(beta, self.beta_rel_w, x)
        if self.zero_read or readout_mode == "zero_read":
            beta = torch.zeros_like(beta)
        return alpha[:n].clamp(0, 1), beta[:n].clamp(0, 1)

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

        if self.ortho_read and read_intervention != "zero":
            reads = self.intervene_reads(reads, local, "ortho")
        if freeze_gate:
            gate = gates(reads)
        if readout_mode == "zero_read" or self.zero_read:
            read_intervention = "zero"
        if read_intervention != "none":
            reads = self.intervene_reads(reads, local, read_intervention, permute_reads)
            if self.ortho_read and read_intervention == "permute":
                reads = self.intervene_reads(reads, local, "ortho")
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
        use_kernel: bool | None = None, initial_state=None, initial_count=None, valid=None,
    ):
        """Read after each rounded write. An optional leading batch axis is preserved.

        Keys and values are [G,T,D], queries [T,H,D], state [G*blocks,dk,dv].
        Raw counts are [T], effective counts [T,G,blocks], both uncapped.
        False entries in valid [B,T] preserve both the state and the count.
        """
        if count_mode not in _COUNT_MODES:
            raise ValueError(f"Unsupported count_mode {count_mode!r}; expected {_COUNT_MODES}")
        batched = key.ndim == 4
        batch = key.size(0) if batched else 1
        length = key.size(-2)
        groups, blocks, dv = self.groups, self.blocks, self.dv
        queries = self.heads // groups
        # Project all tokens together. Only the scan distinguishes batch from time.
        if batched:
            key = key.transpose(0, 1).flatten(1, 2)
            query = query.flatten(0, 1)
        tokens = batch * length
        u, eta, log_w, delta = self.writes(_pad_rows(key, 1))
        r = self.reads(_pad_rows(query))
        heads, rows, dk = u.shape
        value = value.reshape(batch, groups, length, blocks, dv)
        reads = u.new_empty(batch, length, self.heads, blocks, dv)
        raw = count_mode == "raw"
        count_width = 1 if raw else heads
        count_dtype = torch.long if raw else torch.float32
        if initial_count is None:
            start = u.new_zeros(batch, count_width, dtype=count_dtype)
        else:
            start = torch.as_tensor(initial_count, device=u.device, dtype=count_dtype)
            start = start.reshape(-1, count_width).expand(batch, -1)
        counts = start.new_empty(batch, length, count_width)
        if (
            use_kernel is not False and use_triton is not False and u.is_cuda and length > 0
            and state_dtype in (torch.float16, torch.bfloat16, torch.float32)
            and dk in (64, 128, 256) and dv % 4 == 0
            and torch.Tensor.to is _ORIG_TENSOR_TO  # Preserve per-write observers.
        ):
            state = u.new_empty(batch, heads, dk, dv, dtype=state_dtype)
            initial = state[:0] if initial_state is None else initial_state.reshape_as(state)
            with torch.cuda.device(u.device):
                _recurrent_kernel(
                    groups, blocks, queries, dk, dv, str(value.dtype).removeprefix("torch."),
                    str(state_dtype).removeprefix("torch."),
                    None if initial_state is None else str(initial.dtype).removeprefix("torch."),
                    delta is not None, count_mode, valid is not None,
                )(
                    u.contiguous(), value.contiguous(), eta.squeeze(-1).contiguous(),
                    log_w.contiguous(),
                    u.new_empty(0, rows, dk) if delta is None else delta.contiguous(),
                    r.permute(0, 3, 1, 2, 4).contiguous(),
                    initial.contiguous(), start.contiguous(),
                    (valid.contiguous() if valid is not None
                     else u.new_empty(0, length, dtype=torch.bool)),
                    reads.unflatten(2, (groups, queries)), state, counts,
                )
            if not batched:
                state = state[0]
        else:
            def streams(x):
                return x[:, :tokens].unflatten(1, (batch, length)).transpose(0, 1).flatten(0, 1)

            u, eta, log_w = map(streams, (u, eta, log_w))
            if delta is not None:
                delta = streams(delta)
            v = value.float().transpose(2, 3).flatten(0, 2)
            r = r[:, :, :tokens].unflatten(2, (batch, length)).permute(2, 0, 1, 3, 4, 5)
            state = (u.new_zeros(batch * heads, dk, dv, dtype=state_dtype)
                     if initial_state is None else initial_state.reshape(batch * heads, dk, dv))
            if valid is not None:
                active = valid[:, None].expand(-1, heads, -1).reshape(batch * heads, length)
            if raw:
                steps = (torch.arange(1, length + 1, device=u.device) if valid is None
                         else valid.cumsum(1))
                counts = start[:, None] + steps[..., None]
            else:
                w_bar = _key_dot(u.square(), log_w.exp().unsqueeze(-1)).squeeze(-1)
                n_cur = start.flatten()
            for t in range(length):
                decayed = log_w[:, t].exp().unsqueeze(-1) * state.float()
                u_t = u[:, t]
                pred = _key_dot(u_t, decayed)
                key_t = eta[:, t] * u_t
                erase = key_t if delta is None else key_t + delta[:, t]
                nxt = (decayed + key_t.unsqueeze(-1) * v[:, t, None]
                       - erase.unsqueeze(-1) * pred.unsqueeze(1))
                if valid is not None:
                    nxt = torch.where(active[:, t, None, None], nxt, state)
                state = nxt.to(state_dtype)
                st = state.float().unflatten(0, (batch, groups, blocks))
                result = _key_dot(r[:, :, :, t], st.unsqueeze(3))
                reads[:, t] = result.transpose(2, 3).flatten(1, 2)
                if not raw:
                    inc = eta[:, t, 0] if count_mode == "neff_eta" else 1.0
                    updated_count = w_bar[:, t] * n_cur + inc
                    n_cur = (updated_count if valid is None else
                             torch.where(active[:, t], updated_count, n_cur))
                    counts[:, t] = n_cur.view(batch, heads)
            if batched:
                state = state.unflatten(0, (batch, heads))
        counts = counts.squeeze(-1) if raw else counts.unflatten(-1, (groups, blocks))
        if not batched:
            return reads[0], state, counts[0]
        return reads, state, counts

    @staticmethod
    def format_counts(
        counts: torch.Tensor, *, count_mode: str = "raw", clamp_counts: int | None = None,
    ) -> torch.Tensor:
        if count_mode == "neff_unit_groupmean" and counts.ndim >= 3:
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
        use_kernel: bool | None = None,
        readout_mode: str = "learned",
        linear_scale: float = 0.4,
        read_intervention: str = "none",
        permute_reads: torch.Tensor | None = None,
        freeze_gate: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Round the persistent state before every read and subsequent write.

        Set ``use_kernel=False`` or ``use_triton=False`` to select the PyTorch reference.
        """
        reads_out, state, counts = self.sequential_reads(
            key, value, query, state_dtype=state_dtype, count_mode=count_mode,
            use_triton=use_triton, use_kernel=use_kernel,
        )
        local_hbd = local.float().unflatten(-1, (self.blocks, self.dv))
        counts = self.format_counts(counts, count_mode=count_mode, clamp_counts=clamp_counts)
        blended = self.blend_reads(
            query, logz, counts, reads_out, local_hbd, readout_mode=readout_mode,
            linear_scale=linear_scale, read_intervention=read_intervention,
            permute_reads=permute_reads, freeze_gate=freeze_gate, gate_scale=gate_scale,
        )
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
