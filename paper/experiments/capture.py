"""Cache frozen teacher inputs for fitting a small independent grouped state."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from .check_read import load_teacher
from .sample import packed_rows


@torch.no_grad()
def capture(args):
    teacher = load_teacher(args.teacher, torch.device("cpu"))
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20270104)
    features = {}

    def record(layer, inputs, kwargs):
        features[str(layer.layer_idx)] = kwargs["hidden_states"].contiguous()

    with ExitStack() as hooks:
        for block in teacher.model.layers:
            if hasattr(block, "self_attn"):
                hooks.enter_context(block.self_attn.register_forward_pre_hook(
                    record, with_kwargs=True,
                ))
        for split, n in (("val", args.val), ("train", args.train)):
            for i, (row, ids) in enumerate(packed_rows(args.tokens, split, n, rng)):
                dest = args.out / f"{split}-{i:03d}.safetensors"
                assert not dest.exists()
                tokens = torch.from_numpy(ids[None].astype(np.int64))
                teacher.model(input_ids=tokens, use_cache=False)
                save_file(features, dest)
                print(json.dumps(dict(split=split, index=i, row=row,
                                      sha256=hashlib.sha256(ids).hexdigest())), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("teacher", "tokens", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--train", type=int, default=16)
    parser.add_argument("--val", type=int, default=2)
    capture(parser.parse_args())
