"""Counterfactual reads on a frozen model. Only unpadded, uncached sequences are used."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
import torch.nn.functional as F

from any2rwkv.tmix.base import HybridSwaRwkvAttention


def mixers(student):
    return [
        block.tmix for block in student.model.layers
        if isinstance(block.tmix, HybridSwaRwkvAttention)
    ]


def dense_far(layer, data, positions):
    """Reference mass and conditional read on the actual input to this layer."""
    q, k, v = data[3:6]
    trace = data[-1].trace
    keys, values = (t.transpose(1, 2).float() for t in (k, v))
    source = torch.arange(q.shape[1], device=q.device)
    h, g = layer.num_kv_heads, layer.kv_groups
    result = []
    for pos in positions.split(128):
        selected = trace.mask(pos.expand(len(q), -1))
        far = ((source >= layer.attention_sink_size) &
               (source <= pos[:, None] - layer.sliding_window_size)) & ~selected
        queries = q[:, pos].unflatten(2, (h, g)).transpose(1, 2).float()
        scores = (queries.flatten(2, 3) @ keys.mT) * layer.attn_scaling
        scores = scores.unflatten(2, (len(pos), g)).masked_fill_(~far.unsqueeze(3), -torch.inf)
        logz = scores.logsumexp(-1).transpose(1, 2).flatten(2, 3)
        mass = (logz - data[-1].log_z[:, pos]).sigmoid()
        read = scores.softmax(-1).flatten(2, 3) @ values
        read = read.unflatten(2, (len(pos), g)).transpose(1, 2).flatten(2, 3)
        result.append((mass, read))
    return tuple(torch.cat(xs, dim=1) for xs in zip(*result, strict=True))


def bucket_means(layer, data, positions):
    """Compute analytical positive averages on each sampled evicted prefix."""
    sal = data[-1]
    k, v = (t.repeat_interleave(layer.kv_groups, 2) for t in (sal.key, sal.value))
    phi = layer._positive_key(k)[0].transpose(0, 1)
    values = v[0].transpose(0, 1).float()
    start = layer.recurrent_start
    results = []
    total, numerator = 0, 0
    for end in positions:
        block = phi[:, start:end + 1]
        total = total + block.sum(1)
        numerator = numerator + block.mT @ values[:, start:end + 1]
        results.append(numerator / total.unsqueeze(-1))
        start = end + 1
    return torch.stack(results)


def bracket(means, local, gate, weight, target, mass, steps, *, free=False):
    """Optimize on FP32 atoms. Evaluate both endpoints in FP64."""
    scale = gate if free else mass.unsqueeze(-1) * gate
    atoms = (means - local.unsqueeze(-2)) * scale.unsqueeze(-2)
    with torch.enable_grad():
        logits = torch.zeros_like(atoms[..., 0], requires_grad=True)
        params = [logits]
        if free:
            gate_logit = torch.logit(mass, eps=1e-6).requires_grad_()
            params.append(gate_logit)
        opt = torch.optim.Adam(params, lr=0.18)
        for _ in range(steps):
            probs = logits.softmax(-1)
            if free:
                probs = probs * gate_logit.sigmoid().unsqueeze(-1)
            parts = (probs.unsqueeze(-2) @ atoms).squeeze(-2)
            loss = (F.linear(parts.flatten(1), weight) - target).square().sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    probs = logits.detach().double().softmax(-1)
    if free:
        probs = probs * gate_logit.detach().double().sigmoid().unsqueeze(-1)
    parts = (probs.unsqueeze(-2) @ atoms.double()).squeeze(-2)
    diff = F.linear(parts.flatten(1), weight.double()) - target.double()
    n = F.normalize(diff, dim=1)
    direction = (n @ weight.double()).view_as(parts)
    minima = (atoms.double() @ direction.unsqueeze(-1)).squeeze(-1).amin(-1)
    if free:
        minima = minima.clamp_max(0)
    support = (minima.sum(-1) - (target * n).sum(-1)).clamp_min(0)
    lower, upper = support.square().sum(), diff.square().sum()
    assert lower <= upper + 1e-8 * (1 + upper)
    return [lower.item(), upper.item()]


def diagnose(layer, data, local, p, u, value, signed, positive, count, steps):
    positions = torch.linspace(layer.recurrent_start, local.size(1) - 1, count)
    positions = positions.round().long().tolist()
    idx = torch.tensor(positions, device=local.device)
    m, far = (x[0] for x in dense_far(layer, data, idx))
    means = bucket_means(layer, data, positions)
    gate = data[1][0, idx].float().view_as(far)
    weight = layer.o_proj.weight.float()
    local, p, u, value, signed, positive = (
        x[0, idx] for x in (local, p, u, value, signed, positive)
    )

    def project(x):
        return F.linear((x * gate).flatten(1), weight)

    y = project(m.unsqueeze(-1) * (far - local))
    error_m = project((u - m).unsqueeze(-1) * (far - local))
    error_v = project(u.unsqueeze(-1) * (value - far))
    at_true_mass = project(m.unsqueeze(-1) * (value - far))
    err_b = project(p.unsqueeze(-1) * (positive - local)) - y
    err_r = project(u.unsqueeze(-1) * (signed - local)) - y
    return {
        "layer": layer.layer_idx,
        "energy": y.square().sum().item(),
        "p": bracket(means, local, gate, weight, y, p, steps),
        "m": bracket(means, local, gate, weight, y, m, steps),
        "free": bracket(means, local, gate, weight, y, p, steps, free=True),
        "true_mass": at_true_mass.square().sum().item(),
        "true_mass_ratio": m.mean().item(),
        "effective_mass_ratio": u.mean().item(),
        "err_p": err_b.square().sum().item(),
        "err_r_at_u": err_r.square().sum().item(),
        "mass": error_m.square().sum().item(),
        "content": error_v.square().sum().item(),
        "interaction": 2 * (error_m * error_v).sum().item(),
        "joint": (error_m + error_v).square().sum().item(),
    }


class Read:
    def __init__(self, layer, mode, output, count, steps):
        self.layer = layer
        self.frontend = layer._frontend_inputs
        self.route = layer._positive_route
        self.mode, self.output, self.count, self.steps = mode, output, count, steps

    def capture(self, *args, **kwargs):
        self.data = self.frontend(*args, **kwargs)
        return self.data

    def observe_beta(self, module, args, result):
        self.beta = (self.layer.kernel_state_content_logit + result).sigmoid()

    def replace(self, log_f, log_b, log_l, router, local, signed, positive):
        layer, mode = self.layer, self.mode
        data, self.data = self.data, None
        if mode in {"slots", "larger", "window"}:
            return local, torch.ones_like(router[..., None])
        candidate, residual = self.route(log_f, log_b, log_l, router, local, signed, positive)
        rho = residual.squeeze(-1)
        p, alpha = (log_f - log_l).sigmoid(), router.sigmoid()
        u = torch.lerp(alpha, p, rho)
        share = (rho * p * self.beta) / u.clamp_min(1e-30)
        value = torch.lerp(signed, positive, share.unsqueeze(-1))

        if mode == "certificate":
            self.output.append(diagnose(
                layer, data, local, p, u, value, signed, positive, self.count, self.steps,
            ))
            return candidate, residual
        if mode == "signed":
            return candidate, torch.zeros_like(residual)
        if mode == "positive":
            return torch.lerp(local, positive, p.unsqueeze(-1)), torch.ones_like(residual)
        if mode == "signed_at_u":
            value = signed
        elif mode == "positive_at_u":
            value = positive
        elif mode in {"mass", "content", "both"}:
            idx = torch.arange(layer.recurrent_start, local.size(1), device=local.device)
            m, far = dense_far(layer, data, idx)
            if mode in {"mass", "both"}:
                u[:, idx] = m
            if mode in {"content", "both"}:
                value[:, idx] = far
        elif mode != "reconstructed":
            raise ValueError(mode)
        return torch.lerp(local, value, u.unsqueeze(-1)), torch.ones_like(residual)


@contextmanager
def intervene(student, mode, budget, *, count=64, steps=200):
    """Use the original forward for scoring. Only the read or exact-set budget changes."""
    output = []
    if mode.startswith("keep-"):
        budget = dict(budget, slots=int(mode.split("-")[1]))
        mode = "larger"
    with ExitStack() as stack:
        if mode not in {"dual", "original"}:
            for layer in mixers(student):
                if mode in {"larger", "window"}:
                    slots = budget["slots"] if mode == "larger" else 0
                    window = layer.sliding_window_size if mode == "larger" else budget["window"]
                    stack.enter_context(patch.object(layer, "heavy_hitter_slots", slots))
                    stack.enter_context(patch.object(layer, "sliding_window_size", window))
                    start = layer.attention_sink_size + window + slots
                    stack.enter_context(patch.object(layer, "recurrent_start", start))
                read = Read(layer, mode, output, count, steps)
                stack.enter_context(patch.object(layer, "_frontend_inputs", read.capture))
                stack.enter_context(patch.object(layer, "_positive_route", read.replace))
                stack.enter_context(layer.kernel_state_content.register_forward_hook(read.observe_beta))
        yield output
