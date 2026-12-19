"""Spot-check 8K documents with CPU kernels and the compact KV-only implementation."""

import argparse
import inspect
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
from transformers.utils import logging

from examples.qwen3_5.convert import _load_global_kl_target, load_source

from .compact import compact
from .study import divergences


@torch.no_grad()
def load_teacher(path, device):
    logging.set_verbosity_error()
    logging.disable_progress_bar()
    if device.type == "cpu":
        # Force native Torch functions even if CUDA extensions are also installed.
        for name in ("causal_conv1d_fn", "torch_chunk_gated_delta_rule",
                     "torch_recurrent_gated_delta_rule"):
            setattr(qwen, name, inspect.unwrap(getattr(qwen, name)))
    return load_source(path, dtype=torch.bfloat16, device=device, preserve_gdn_precision=True)


@torch.no_grad()
def load_pair(args, device=torch.device("cpu")):
    teacher = load_teacher(args.teacher, device)
    student = _load_global_kl_target(args.student, teacher, device, torch.bfloat16)
    student.enable_decode_cuda_graph(False)
    return teacher, student


@torch.no_grad()
def run(args):
    teacher, student = load_pair(args)
    ids = torch.from_numpy(np.load(args.data)).long()
    for i in args.index:
        tokens = ids[i:i + 1]
        x = teacher.model(input_ids=tokens, use_cache=False).last_hidden_state
        for slots in args.slots:
            policy = compact(student, "larger", dict(slots=slots)) if slots else nullcontext()
            with policy:
                y = student.model(input_ids=tokens, use_cache=bool(slots)).last_hidden_state
            scores = divergences(teacher, student, x, y, tokens.roll(-1, dims=1))
            name = f"keep-{slots}" if slots else "dual"
            row = dict(index=i, mode=name, **scores)
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("teacher", "student", "data"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--index", type=int, nargs="+", required=True)
    parser.add_argument("--slots", type=int, nargs="+", default=[384, 417, 512, 2996, 0],
                        help="Number of selected keys. Zero requests the complete dual model.")
    run(parser.parse_args())
