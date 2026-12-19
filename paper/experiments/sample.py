"""Build the disjoint attention study split and balanced synthetic lookup prompts."""

import argparse
import hashlib
import json
import mmap
import random
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

LENGTH = 8192
CATEGORIES = ("arxiv_cs", "arxiv_math", "arxiv_physics", "github_python")


def records(path, columns):
    table = pq.ParquetFile(path)
    for batch in table.iter_batches(batch_size=128, columns=columns):
        yield from batch.to_pylist()


def candidates(root, tok, counts):
    math = root / "Nemotron-SFT-Math-v4/data/train-00011-of-00012.parquet"
    for i, doc in enumerate(records(math, ["messages"])):
        if any(m.get("tool_calls") for m in doc["messages"]):
            continue
        messages = [{k: v for k, v in m.items() if v} for m in doc["messages"]]
        if sum(len(m.get("reasoning_content", "")) for m in messages) < 16000:
            continue
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        yield "math", i, text
        if counts["math"] == 64:
            break
    other = root / "uncheatable-eval-2026-07/data/test-00000-of-00001.parquet"
    for i, doc in enumerate(records(other, ["untruncated_content", "category"])):
        if doc["category"] in CATEGORIES:
            yield doc["category"], i, doc["untruncated_content"]


def select(root, tok, originals):
    selected = {}
    counts = Counter()
    seen = set()
    for source, row, text in candidates(root, tok, counts):
        quota = 64 if source == "math" else 16
        if counts[source] == quota or not text or len(text) < 16000:
            continue
        ids = tok.encode(text[:90000], add_special_tokens=False)[:LENGTH]
        if len(ids) < LENGTH:
            continue
        tokens = np.array(ids, dtype="<u4")
        signature = tokens[128:224].tobytes()
        if signature in seen or any(f.find(signature) >= 0 for f in originals):
            continue
        seen.add(signature)
        digest = hashlib.sha256(tokens).hexdigest()
        selected[source, counts[source]] = tokens, dict(source=source, row=row, digest=digest)
        counts[source] += 1
        if len(selected) == 128:
            break
    order = [item for i in range(64) for item in (("math", i), (CATEGORIES[i % 4], i // 4))]
    return [selected[key] for key in order]


def lookup(tok, length, sample):
    """A random permutation of 32 records with four instances of each label."""
    rng = random.Random(20270104 + sample)
    keys = rng.sample(range(100000, 1000000), 32)
    labels = list("ABCDEFGH" * 4)
    rng.shuffle(labels)
    target = (2, 10, 19, 28)[sample % 4]

    def encode(s):
        return tok.encode(s, add_special_tokens=False)

    intro = encode("Read the archive. Each record maps one ID to a letter from A to H.\n")
    end = encode(f"\nLook up ID {keys[target]}. Return its letter only.\nID {keys[target]} =")
    records = [encode(f"\nID {k} = {v}\n") for k, v in zip(keys, labels, strict=True)]
    filler = encode("The archive contains operational notes for the regional office. "
                    "A copy of the monthly inventory was placed on the central shelf. "
                    "The clerk reviewed the entries and returned the log to storage.\n")
    gap = length - len(intro) - len(end) - sum(map(len, records))
    padding = filler * (gap // len(filler) + 1)
    prompt = list(intro)
    for i, record in enumerate(records):
        prompt += padding[gap * i // 32:gap * (i + 1) // 32] + record
    prompt += end
    options = [encode(" " + c) for c in "ABCDEFGH"]
    assert len(prompt) == length and all(len(x) == 1 for x in options)
    return prompt, [x[0] for x in options], ord(labels[target]) - ord("A"), target


def long_documents(root, tok, exclude):
    path = root / "uncheatable-eval-2026-07/data/test-00000-of-00001.parquet"
    categories = ("arxiv_math", "arxiv_physics", "arxiv_cs", "arxiv_other")
    counts = Counter()
    selected = {}
    for i, doc in enumerate(records(path, ["untruncated_content", "category"])):
        cat = doc["category"]
        if i in exclude or cat not in categories or counts[cat] == 6:
            continue
        text = doc["untruncated_content"]
        if not text or len(text) < 65000:
            continue
        tokens = tok.encode(text[:220000], add_special_tokens=False)
        if len(tokens) >= 32768:
            ids = np.array(tokens[:32768], dtype="<u4")
            meta = dict(source=cat, row=i, digest=hashlib.sha256(ids).hexdigest())
            selected[cat, counts[cat]] = ids, meta
            counts[cat] += 1
            if len(selected) == 24:
                break
    return [selected[cat, i] for i in range(6) for cat in categories]


def replay(root, tok, manifest, out):
    """Recover the evaluation tensors without needing access to training streams."""
    splits = json.loads(manifest.read_text())
    wanted = {}
    for split, rows in splits.items():
        for rec in rows:
            wanted[rec["source"], rec["row"]] = (split, rec["digest"])
    sources = (
        ("Nemotron-SFT-Math-v4/data/train-00011-of-00012.parquet", ["messages"]),
        ("uncheatable-eval-2026-07/data/test-00000-of-00001.parquet",
         ["untruncated_content", "category"]),
    )
    recovered = {}
    for path, columns in sources:
        last = max(i for src, i in wanted if (src == "math") == ("messages" in columns))
        for i, doc in enumerate(records(root / path, columns)):
            if i > last:
                break
            key = doc.get("category", "math"), i
            if key not in wanted:
                continue
            split, digest = wanted[key]
            if key[0] == "math":
                msgs = [{k: v for k, v in m.items() if v} for m in doc["messages"]]
                text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            else:
                text = doc["untruncated_content"]
            chars, length = (90000, LENGTH) if split == "heldout" else (220000, 32768)
            token_ids = tok.encode(text[:chars], add_special_tokens=False)[:length]
            ids = np.array(token_ids, dtype="<u4")
            if hashlib.sha256(ids).hexdigest() != digest:
                raise ValueError(f"Tokenizer or document mismatch for {key}")
            recovered[key] = ids
    out.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        data = np.stack([recovered[r["source"], r["row"]] for r in rows])
        np.save(out / f"{split}.npy", data)
        print(split, data.shape)


def replay_packed(root, tok, manifest, out):
    """Reconstruct just the stream rows used to fit and align the grouped states."""
    rows = json.loads(manifest.read_text())
    wanted = defaultdict(set)
    for row in rows:
        for shard, index in row["records"]:
            wanted[shard].add(index)
    recovered = {}
    for shard, indices in wanted.items():
        corpus = "Nemotron-SFT-Math-v4" if shard.startswith("train-") else "Nemotron-SFT-Agentic-v2"
        for i, doc in enumerate(records(root / corpus / "data" / shard, ["messages"])):
            if i not in indices:
                continue
            messages = [{k: v for k, v in m.items() if v} for m in doc["messages"]]
            for message in messages:
                for call in message.get("tool_calls", []):
                    fn = call["function"]
                    fn["arguments"] = json.loads(fn["arguments"])
            text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            recovered[shard, i] = tok.encode(text, add_special_tokens=False)
            if i == max(indices):
                break
    end = tok.convert_tokens_to_ids("<|endoftext|>")
    packed = {}
    for row in rows:
        ids = []
        for shard, index in row["records"]:
            ids.extend(recovered[shard, index])
            ids.append(end)
        key = f"{row['split']}_{row['row']}"
        packed[key] = np.asarray(ids[:LENGTH], dtype="<u4")
        if hashlib.sha256(packed[key]).hexdigest() != row["sha256"]:
            raise ValueError(f"Packed sequence mismatch for {key}")
    print(len(recovered), "source records,", len(packed), "verified sequences")
    with out.open("xb") as file:
        np.savez(file, **packed)


def packed_rows(path, split, count, rng):
    """Sample the original stream indices, including when only those rows are available."""
    if path.suffix == ".npz":
        size = 8192 if split == "train" else 128
        with np.load(path) as data:
            for row in rng.choice(size, size=count, replace=False):
                yield int(row), data[f"{split}_{row}"]
        return
    if path.is_dir():
        path = path / f"{split}_8192.bin"
    data = np.memmap(path, mode="r", dtype="<u4").reshape(-1, LENGTH)
    for row in rng.choice(len(data), size=count, replace=False):
        yield int(row), data[row]


def web_training(path, tok, out):
    """First 32 long FineWeb-Edu documents, disjoint from the evaluation signatures."""
    if path.suffix == ".jsonl":
        rows = map(json.loads, path.open())
    else:
        rows = records(path, ["text"])
    evaluation = [row[128:224].astype("<u4").tobytes()
                  for split in ("heldout", "long") for row in np.load(out / f"{split}.npy")]
    seen, selected = set(), []
    with (out / "web_8192.bin").open("xb") as file:
        for i, row in enumerate(rows):
            text = row["text"]
            if len(text) < 16000:
                continue
            ids = tok.encode(text[:90000], add_special_tokens=False)[:LENGTH]
            if len(ids) < LENGTH:
                continue
            raw = np.asarray(ids, dtype="<u4").tobytes()
            signature = raw[128 * 4:224 * 4]
            if signature in seen or any(token_span in raw for token_span in evaluation):
                continue
            seen.add(signature)
            file.write(raw)
            selected.append(dict(row=i, sha256=hashlib.sha256(raw).hexdigest()))
            if len(selected) == 32:
                break
    assert len(selected) == 32
    (out / "web.json").write_text(json.dumps(selected, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("datasets", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--long", action="store_true")
    parser.add_argument("--web", action="store_true")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--packed", type=Path)
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model)
    if args.packed:
        replay_packed(args.datasets, tok, args.packed, args.out)
        return
    if args.web:
        web_training(args.datasets, tok, args.out)
        return
    if args.manifest:
        replay(args.datasets, tok, args.manifest, args.out)
        return
    if args.long:
        meta = json.loads((args.out / "heldout.json").read_text())
        exclude = {x["row"] for x in meta if x["source"] != "math"}
        data = long_documents(args.datasets, tok, exclude)
        np.save(args.out / "long.npy", np.stack([tokens for tokens, _ in data]))
        (args.out / "long.json").write_text(json.dumps([meta for _, meta in data], indent=2))
        print(Counter(meta["source"] for _, meta in data))
        return
    with ExitStack() as stack:
        files = []
        for split in ("train", "val"):
            path = args.datasets / f"any2rwkv/thinking-8192/{split}_8192.bin"
            f = stack.enter_context(path.open("rb"))
            files.append(stack.enter_context(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)))
        data = select(args.datasets, tok, files)
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "heldout.npy", np.stack([tokens for tokens, _ in data]))
    (args.out / "heldout.json").write_text(json.dumps([meta for _, meta in data], indent=2))
    print(Counter(meta["source"] for _, meta in data))


if __name__ == "__main__":
    main()
