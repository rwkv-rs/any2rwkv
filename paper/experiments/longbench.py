"""Greedy generation with real decoding caches on two English LongBench tasks."""

import argparse
import hashlib
import json
import os
import random
import re
import string
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from .check_read import load_pair
from .compact import compact
from .study import capacities

TASKS = {
    "hotpotqa": "a0005ab2a1bc2ac3a70352dccbf96cccc4e0aac6bb677f6a55180fa51b92ef6f",
    "passage_retrieval_en": "0f34d2955bfc9bd21ccaa3f4c5aa4e41263aaf83d3fb6002ff7118c134f1eabd",
}


def encode(tok, task, doc):
    if task == "hotpotqa":
        text = (doc["context"] +
                "\n\nAnswer the question using the passages above. Give only the short answer, "
                "without an explanation.\nQuestion: " + doc["input"] + "\nAnswer:")
    else:
        text = (doc["context"] +
                "\n\nFind the paragraph summarized below. Reply only with Paragraph N, where N "
                "is its number.\nSummary: " + doc["input"] + "\nAnswer:")
    prompt = tok.apply_chat_template([dict(role="user", content=text)], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    return tok.encode(prompt, add_special_tokens=False)


def prepare(args):
    tok = AutoTokenizer.from_pretrained(args.teacher)
    with args.out.open("x") as file:
        for task, expected in TASKS.items():
            data = (args.data / f"{task}.jsonl").read_bytes()
            assert hashlib.sha256(data).hexdigest() == expected
            rows = list(enumerate(map(json.loads, data.splitlines())))
            random.Random(20270104).shuffle(rows)
            lengths = []
            for row, doc in rows:
                ids = encode(tok, task, doc)
                if not 8192 <= len(ids) <= 16384:
                    continue
                digest = hashlib.sha256(np.asarray(ids, dtype="<u4").tobytes()).hexdigest()
                record = dict(task=task, index=len(lengths), row=row, length=len(ids),
                              digest=digest, ids=ids, answers=doc["answers"])
                print(json.dumps(record), file=file)
                lengths.append(len(ids))
            print(task, len(lengths), min(lengths), np.mean(lengths), max(lengths))


def normalize(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def score(task, response, gold):
    if task == "passage_retrieval_en":
        numbers = re.findall(r"\d+", response)
        return float(numbers == re.findall(r"\d+", gold))
    predicted, answer = normalize(response), normalize(gold)
    overlap = sum((Counter(predicted) & Counter(answer)).values())
    return 2 * overlap / (len(predicted) + len(answer)) if overlap else 0.0


def rescore(args):
    """Check saved responses against reconstructed prompts and the original references."""
    tok = AutoTokenizer.from_pretrained(args.teacher)
    inputs = {}
    with args.data.open() as source:
        for row in map(json.loads, source):
            ids = np.asarray(row.pop("ids"), dtype="<u4")
            assert hashlib.sha256(ids).hexdigest() == row["digest"]
            inputs[row["task"], row["index"]] = row
    counts, truncated, invalid = Counter(), Counter(), Counter()
    with args.out.open() as file:
        for row in map(json.loads, file):
            task, mode = row["task"], row["mode"]
            prompt = inputs[task, row["index"]]
            assert all(row[k] == prompt[k] for k in ("digest", "length", "row"))
            tokens = row["output"]
            response = tok.decode(tokens, skip_special_tokens=True).strip()
            assert row["score"] == max(score(task, response, ref) for ref in prompt["answers"])
            counts[task, mode] += 1
            if len(tokens) == (24 if task == "hotpotqa" else 10):
                truncated[task, mode] += 1
            if task == "passage_retrieval_en" and len(re.findall(r"\d+", response)) != 1:
                invalid[mode] += 1
    print(sum(counts.values()), "verified scores", counts)
    print("At token cap", truncated, "retrieval format errors", invalid)


def greedy(model, ids, stop, limit):
    cache, output = None, []
    for _ in range(limit):
        result = model(input_ids=ids, cache=cache, use_cache=True, logits_to_keep=1)
        cache = result.cache
        ids = result.logits[:, -1].argmax(-1, keepdim=True)
        token = ids.item()
        if token in stop:
            break
        output.append(token)
    return output


@torch.no_grad()
def evaluate(args):
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(args.teacher)
    stop = {tok.eos_token_id, tok.pad_token_id}
    teacher, student = load_pair(args, device)
    args.out.mkdir(parents=True, exist_ok=True)
    budget = None
    with args.data.open() as source, (args.out / f"rank-{rank}.jsonl").open("x") as target:
        for line in source:
            row = json.loads(line)
            if row["index"] >= args.count or row["index"] % world != rank:
                continue
            ids = torch.tensor([row.pop("ids")], device=device)
            answers = row.pop("answers")
            if budget is None:
                budget = capacities(student, ids)
            task = row["task"]
            limit = 24 if task == "hotpotqa" else 10
            for mode in ("original", "slots", "dual", "window", "larger"):
                model = teacher if mode == "original" else student
                policy = nullcontext()
                if mode == "slots":
                    policy = compact(student, "larger", dict(slots=384))
                elif mode in ("larger", "window"):
                    policy = compact(student, mode, budget)
                with policy:
                    tokens = greedy(model, ids, stop, limit)
                answer = tok.decode(tokens, skip_special_tokens=True).strip()
                value = max(score(task, answer, ref) for ref in answers)
                record = dict(**row, mode=mode, output=tokens, score=value)
                print(json.dumps(record, allow_nan=False), file=target, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("teacher", "data", "out"):
        parser.add_argument(name, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--student", type=Path)
    mode.add_argument("--rescore", action="store_true")
    parser.add_argument("--count", type=int, default=128)
    args = parser.parse_args()
    if args.rescore:
        rescore(args)
    elif args.student:
        evaluate(args)
    else:
        prepare(args)
