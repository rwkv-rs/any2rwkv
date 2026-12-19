"""Fit signed or additive shared states independently on cached teacher activations."""

import argparse
import copy
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .grouped import GroupedState


def scores(case, read, logits, projection):
    gate, local, mass, far = (case[k].float() for k in ("gate", "local", "mass", "far"))

    def project(value, prob):
        return F.linear(((value - local) * gate * prob[..., None]).flatten(1), projection)

    target = project(far, mass)
    diff = project(read, logits.sigmoid()) - target
    nmse = diff.square().mean() / target.square().mean()
    calibration = F.binary_cross_entropy_with_logits(logits, mass)
    return nmse, calibration


@torch.no_grad()
def validate(net, rows, projection):
    errors = []
    for row in rows:
        read, logits = net(row)
        errors.append(scores(row, read, logits, projection)[0].item())
    return sum(errors) / len(errors)


@torch.no_grad()
def calibrate(net, rows, projection):
    """Fit one bounded attenuation per head on the validation split after BF16 writes."""
    design, labels = [], []
    for row in rows:
        q, gate, local = (row[k].float() for k in ("query", "gate", "local"))
        read, state = net.sequential(row["key"], row["value"], q, stride=64)
        assert state.untyped_storage().nbytes() == 65536
        counts = torch.arange(1, len(q) + 1) * 64
        prob = net.logits(q, row["logz"], counts).sigmoid()
        target = (row["far"] - local) * row["mass"][..., None] * gate
        pred = (read - local) * prob[..., None] * gate
        y = F.linear(target.flatten(1), projection).flatten()
        x = torch.einsum("thd,ohd->toh", pred, projection.unflatten(1, (net.heads, -1)))
        labels.append(y / y.norm())
        design.append(x.flatten(0, 1) / y.norm())
    x, y = torch.cat(design), torch.cat(labels)
    gram, corr = x.T @ x, x.T @ y
    gain = torch.ones_like(net.gain)
    original = (x @ gain - y).square().sum() / len(rows)
    for _ in range(32):
        for h in range(net.heads):
            gain[h] += (corr[h] - gram[h] @ gain) / gram[h, h]
            gain[h].clamp_(0, 1)
    net.gain.copy_(gain)
    final = (x @ gain - y).square().sum() / len(rows)
    return original.item(), final.item()


def fit(args, layer):
    start = time.monotonic()
    seed = 20270104 + layer
    torch.manual_seed(seed)
    net = GroupedState(erase=not args.additive)
    key = f"model.language_model.layers.{layer}.self_attn.o_proj.weight"
    index = args.teacher / "model.safetensors.index.json"
    shard = (json.loads(index.read_text())["weight_map"][key] if index.exists()
             else "model.safetensors")
    with safe_open(args.teacher / shard, framework="pt") as f:
        projection = f.get_tensor(key).float()

    def data(split, n):
        return [load_file(args.data / f"{split}-{i:03d}-{layer}.safetensors") for i in range(n)]

    train, val = data("train", args.train), data("val", 2)
    net.initialize_mass(train, 64)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.1)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=0.0002)
    best = float("inf")
    history = []
    generator = torch.Generator().manual_seed(seed)
    for iteration in range(args.steps + 1):
        if iteration % 16 == 0 or iteration == args.steps:
            error = validate(net, val, projection)
            history.append([iteration, error])
            if error < best:
                best, chosen, params = error, iteration, copy.deepcopy(net.state_dict())
        if iteration == args.steps:
            break
        if iteration % len(train) == 0:
            order = torch.randperm(len(train), generator=generator)
        case = train[order[iteration % len(train)]]
        nmse, mass_loss = scores(case, *net(case), projection)
        opt.zero_grad(set_to_none=True)
        (nmse + 0.25 * mass_loss).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        schedule.step()
    net.load_state_dict(params)
    bf16, calibrated = calibrate(net, val, projection)
    dest = args.out / f"{layer}.safetensors"
    assert not dest.exists()
    save_file(net.state_dict(), dest)
    print(json.dumps(dict(layer=layer, steps=args.steps, train=args.train,
                          erase=net.erase, history=history, chosen=chosen, bf16=bf16,
                          calibrated=calibrated, gains=net.gain.tolist(),
                          seconds=time.monotonic() - start), allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("teacher", "data", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--layers", type=int, nargs="+", default=[3, 7, 11, 15, 19, 23])
    parser.add_argument("--train", type=int, default=16)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--additive", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for layer in args.layers:
        fit(args, layer)
