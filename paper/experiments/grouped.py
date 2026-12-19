"""A 64 by 256 signed recurrent state for each GQA key/value head."""

import torch
import torch.nn.functional as F
from torch import nn


def chunk_scan(u, v, rate, log_decay, chunk, erase, reads=None):
    """FP32 training. Return the states at chunk boundaries or a causal read at each step."""
    groups, length, rank = u.shape
    steps = (length + (chunk - 1 if reads is not None else 0)) // chunk

    def blocks(x):
        if steps * chunk > length:
            x = F.pad(x, (0, 0, 0, steps * chunk - length))
        return x[:, :steps * chunk].unflatten(1, (steps, chunk))

    k, value, beta = (blocks(x) for x in (u, v, rate))
    retain = blocks(log_decay).cumsum(2).exp()
    rhs = beta * (value / retain)
    eye = torch.eye(rank, device=k.device, dtype=k.dtype)
    if erase:
        # Undo intra-chunk decay. Solve for all writes as a function of the entering state.
        tri = (beta * (k @ k.mT)).tril(-1)
        solved = torch.linalg.solve_triangular(
            tri, torch.cat((rhs, beta * k), -1), upper=False, unitriangular=True,
        )
        rhs, transform = solved.split([v.size(-1), rank], -1)
        transition = eye - k.mT @ transform
    else:
        transition = eye
    last = retain[:, :, -1:]
    transition = last * transition
    write = last * (k.mT @ rhs)
    state = u.new_zeros(groups, rank, value.size(-1))
    states = []
    for a, b in zip(transition.unbind(1), write.unbind(1), strict=True):
        state = torch.baddbmm(b, a, state)
        states.append(state)
    states = torch.stack(states, 1)
    if reads is None:
        return states
    entering = F.pad(states[:, :-1], (0, 0, 0, 0, 1, 0))
    if erase:
        rhs = rhs - transform @ entering
    # Within a chunk, the query at i can read writes 0 through i, inclusive.
    q = blocks(reads.flatten(2)).unflatten(-1, reads.shape[2:]).flatten(2, 3)
    weights = (q @ k.mT).unflatten(2, (chunk, -1))
    mask = torch.ones(chunk, chunk, dtype=torch.bool, device=q.device).triu(1)
    weights = weights.masked_fill(mask[:, None], 0).flatten(2, 3)
    result = (q @ entering + weights @ rhs).unflatten(2, (chunk, -1))
    return (result * retain.unsqueeze(-1)).flatten(1, 2)[:, :length]


def step(state, u, v, rate, log_decay, erase):
    """Accumulator temporaries are FP32. Only the rounded output persists across tokens."""
    memory = log_decay.exp().unsqueeze(-1) * state.float()
    error = v - (u.unsqueeze(1) @ memory).squeeze(1) if erase else v
    return torch.baddbmm(memory, (u * rate).unsqueeze(-1), error.unsqueeze(1)).to(state.dtype)


class GroupedState(nn.Module):
    def __init__(self, groups=2, heads=8, width=256, rank=64, erase=True):
        super().__init__()
        self.groups, self.heads, self.rank = groups, heads, rank
        self.erase = erase
        projection = torch.randn(groups, width, rank) / width**0.5
        bias = torch.zeros(groups, 1, rank)
        bias[..., 0] = rank**0.5
        self.key = nn.Parameter(projection)
        self.offset = nn.Parameter(bias)
        self.query = nn.Parameter(projection.repeat_interleave(heads // groups, 0))
        self.read_bias = nn.Parameter(bias.repeat_interleave(heads // groups, 0))
        self.control = nn.Parameter(torch.zeros(groups, width, 2))
        start = [-2.75, -8.0] if erase else [-5.0, -5.5]
        self.initial = nn.Parameter(torch.tensor(start).expand(groups, 1, 2).clone())
        self.ratio = nn.Parameter(torch.zeros(heads, width + 3))
        self.scale = nn.Parameter(torch.ones(heads))
        self.register_buffer("gain", torch.ones(heads))

    def writes(self, key):
        u = F.normalize(key.float() @ self.key + self.offset, dim=-1)
        rate, decay = (key.float() @ self.control + self.initial).unbind(-1)
        return u, rate.sigmoid().unsqueeze(-1), -F.softplus(decay.clamp(-14, -3)).unsqueeze(-1)

    def reads(self, query):
        read = query.transpose(0, 1).float() @ self.query + self.read_bias
        read = F.normalize(read, dim=-1) * self.scale[:, None, None]
        return read.unflatten(0, (self.groups, -1)).transpose(1, 2)

    @staticmethod
    def features(q, logz, counts):
        return torch.cat((q.float(), logz.unsqueeze(-1),
                          counts.float().log()[:, None, None].expand(-1, q.size(1), 1),
                          torch.ones_like(logz).unsqueeze(-1)), dim=-1)

    def logits(self, q, logz, counts):
        return (self.features(q, logz, counts) * self.ratio).sum(-1)

    @torch.no_grad()
    def initialize_mass(self, cases, chunk):
        # Ridge fit for log Z_far - log Z_local. Preserve the analytic offset.
        features, targets = [], []
        for case in cases:
            q, z, m = (case[k] for k in ("query", "logz", "mass"))
            counts = torch.arange(1, len(q) + 1, device=q.device) * chunk
            features.append(self.features(q, z, counts))
            targets.append(torch.logit(m, eps=1e-6) + z - counts.float().log()[:, None])
        x = torch.cat(features).transpose(0, 1).double()
        y = torch.cat(targets).T.double().unsqueeze(-1)
        penalty = torch.eye(x.size(-1), device=x.device, dtype=x.dtype) * (0.05 * x.size(1))
        penalty[-1, -1] = 0
        self.ratio.copy_(torch.linalg.solve(x.mT @ x + penalty, x.mT @ y).squeeze(-1))
        self.ratio[:, -3] -= 1
        self.ratio[:, -2] += 1

    def forward(self, case, chunk=64):
        query, logz = case["query"], case["logz"]
        u, beta, decay = self.writes(case["key"])
        states = chunk_scan(u, case["value"].float(), beta, decay, chunk, self.erase)
        raw = (self.reads(query) @ states).transpose(0, 1).flatten(1, 2)
        counts = torch.arange(1, len(query) + 1, device=logz.device) * chunk
        return raw, self.logits(query, logz, counts)

    def parallel(self, key, value, query, chunk=64):
        u, beta, decay = self.writes(key)
        result = chunk_scan(u, value.float(), beta, decay, chunk, self.erase, self.reads(query))
        return result.transpose(0, 1).flatten(1, 2)

    @torch.no_grad()
    def sequential(self, key, value, query, *, dtype=torch.bfloat16, stride=1):
        """One state update per eviction, with either every read or one per training chunk."""
        u, beta, decay = self.writes(key)
        r = self.reads(query)
        state = torch.zeros(self.groups, self.rank, value.size(-1), dtype=dtype, device=u.device)
        output = []
        for i, inputs in enumerate(zip(u.unbind(1), value.float().unbind(1), beta.unbind(1),
                                       decay.unbind(1), strict=True)):
            state = step(state, *inputs, self.erase)
            if (i + 1) % stride == 0:
                output.append(r[:, len(output)] @ state.float())
        return torch.stack(output).flatten(1, 2), state
