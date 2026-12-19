"""Independently fit the read policies starting before global alignment, at fixed slots."""

import argparse
import json
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
from transformers.utils import logging

from examples.qwen3_5.convert import (
    _calibrate_kernel_states,
    _load_calibration_tokens,
    _load_global_kl_target,
    global_kl_polish,
    load_source,
)

from .interventions import mixers
from .study import divergences


def positive_read(log_f, log_b, log_l, router, local, signed, positive):
    mass = (log_f - log_l).sigmoid().unsqueeze(-1)
    return torch.lerp(local, positive, mass), torch.ones_like(mass)


@contextmanager
def independent_positive(student):
    """Remove signed values AND their RMS feature during calibration, training and scoring."""
    with ExitStack() as changes:
        for layer in mixers(student):
            def counts(log_z_l, pos, raw, start=layer.recurrent_start):
                count = (pos - start + 1).clamp_min(0).float().log1p()
                return count.unsqueeze(-1).expand_as(log_z_l), torch.zeros_like(log_z_l)

            changes.enter_context(patch.object(layer, "_router_stats", counts))
            changes.enter_context(patch.object(layer, "_positive_route", positive_read))
        yield


@torch.no_grad()
def train(args, device):
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    teacher = load_source(args.teacher, device=device, dtype=torch.bfloat16,
                          preserve_gdn_precision=True).to(device)
    student = _load_global_kl_target(
        args.initial, teacher, device, torch.bfloat16,
        heavy_hitter_slots=384, dual_recurrent_state=args.mode != "rwkv",
    )
    assert all(m.dual_recurrent_state == (args.mode != "rwkv") for m in mixers(student))
    student.enable_decode_cuda_graph(False)
    train_ids = _load_calibration_tokens(args.tokens / "train_8192.bin")
    val_ids = _load_calibration_tokens(args.tokens / "val_8192.bin")
    with ExitStack() as stack:
        if args.mode == "positive":
            stack.enter_context(independent_positive(student))
        if args.mode != "rwkv":
            _calibrate_kernel_states(teacher, student, train_ids)
        metrics = global_kl_polish(
            teacher, student, train_ids, validation_ids=val_ids,
            steps=args.steps, lr=0.0015, batch_size=1, grad_accum_steps=8 // world,
            gradient_checkpointing=True, projection_lr_scale=0.0,
            gqa_decay_lr_scale=0.15, decay_lr_scale=0.15, hidden_weight=0.5,
            final_hidden_weight=0.5, recurrent_weight=0.15, kernel_aux_weight=0.0,
            validation_interval=50, seed=args.seed,
            checkpoint=args.out / "best.safetensors",
        )
        if rank == 0:
            (args.out / "alignment.json").write_text(json.dumps(metrics, indent=2))
        with (args.out / f"rank-{rank}.jsonl").open("x") as output:
            for split in ("heldout", "long"):
                data = torch.from_numpy(np.load(args.inputs / f"{split}.npy")).long().to(device)
                for i in range(rank, len(data), world):
                    tokens = data[i:i + 1]
                    x = teacher.model(input_ids=tokens, use_cache=False).last_hidden_state
                    y = student.model(input_ids=tokens, use_cache=False).last_hidden_state
                    stats = divergences(teacher, student, x, y, tokens.roll(-1, dims=1))
                    row = dict(task="realign", mode=args.mode, index=i, split=split, **stats)
                    print(json.dumps(row, allow_nan=False), file=output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("teacher", "initial", "tokens", "inputs", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--mode", choices=("dual", "rwkv", "positive"), required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20270104)
    args = parser.parse_args()
    logging.set_verbosity_error()
    logging.disable_progress_bar()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        assert 8 % dist.get_world_size() == 0
        if dist.get_rank() == 0:
            args.out.mkdir(parents=True)
            assert json.loads((args.initial / "surgery_report.json").read_text())["mode"] == (
                "init_only"
            )
        dist.barrier()
        train(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
