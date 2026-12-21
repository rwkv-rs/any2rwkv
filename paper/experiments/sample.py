"""Build the disjoint attention study split and balanced synthetic lookup prompts."""

import argparse
import hashlib
import json
import mmap
import random
from collections import Counter, defaultdict
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

LENGTH = 8192
CATEGORIES = ("arxiv_cs", "arxiv_math", "arxiv_physics", "github_python")


_EVAL = "uncheatable-eval-2026-07/data/test-00000-of-00001.parquet"
_MATH = "Nemotron-SFT-Math-v4/data/train-00010-of-00012.parquet"
_AGENTIC = "Nemotron-SFT-Agentic-v2/data/search.parquet"
P0_CAPS = {"8k_32": 8192, "32k_24": 32768, "64k_12": 65536, "128k": 131072}


def _documents(source, domain, rows, path=_EVAL):
    return [dict(path=path, source=source, domain=domain, row=i) for i in rows]


P0_NATURAL_MANIFEST = {
    "8k_32": [
        *_documents("math", "math_trace", [1, 5, 6, 8, 14, 20, 24, 25], _MATH),
        *_documents("agentic", "agentic_trace", range(8), _AGENTIC),
        *_documents("arxiv_cs", "non_math_paper", [1024, 1025, 1027, 1028, 1029, 1030, 1031, 1032]),
        *_documents("github_python", "code", [6197, 6203, 6211, 6212, 6214, 6235, 6244, 6245]),
    ],
    "32k_24": [
        *_documents("arxiv_math", "math_paper", [1559, 1573, 1580, 1582, 1584, 1589, 1590, 1591]),
        *_documents("arxiv_physics", "non_math_paper", [2617, 2627, 2673, 2678]),
        *_documents("arxiv_other", "non_math_paper", [2121, 2137, 2152, 2153]),
        *_documents("github_cpp", "code", [4065, 4226, 4238, 4433]),
        *_documents("github_javascript", "code", [4512, 4597, 4624, 4694]),
    ],
    "64k_12": [
        *_documents("arxiv_math", "math_paper", [1895, 1920, 1957, 1967]),
        *_documents("arxiv_physics", "non_math_paper", [2618, 2772, 2801, 2802]),
        *_documents("github_cpp", "code", [4083, 4088]),
        *_documents("github_javascript", "code", [4635, 4780]),
    ],
}

P0_FINGERPRINTS = {
    "qwen": {
        "mixed_48": "cb3d510f838ba111628d5e037b59e59901f6417209402dc84364d800a84f4b44",
        "heldout_0_16": "5e8f148bed28c856968e70ec854f10c41a5512771c76b4657aac0e85019b7904",
        "8k_32": "d5ab72232356cfa08b2b6f925b6ff2821b42f39b1cb71934b6bcab0e3fa949d5",
        "32k_24": "687740c93cae59989c3971c1f881735331b1671d2e3cdbdba0d26465a6649b04",
        "64k_12": "bf4c0a92e79a22fd8a886df3919a4aabbbe4d22c0e5e6964f7c642d3569bfde2",
        "musique_32": "0e01232717932b07ab4c2a1a48e7ddfd24b2c9bf1497433efd5d7b13e3e23c57",
        "multifieldqa_32": "22a2bd9771d60e45a59ee8a46458367ccc9725946c518b118f564682e58b29df",
        "id_64_pairs": "ed3fe3209daf4b7f3efe8f3c9cd71c9ebdd816724a83edc11bfdc640069fbc1d",
    },
    "lfm3": {
        "8k_32": "09f99d7aecad0b3322eb776be59d59a734f38073861fa428ac22018fe0a9fa7a",
        "32k_24": "ddf1c73a2da8139a01ac8a938209e2eea5ebfd2c47fb0a2d718b9bce4a180b28",
        "64k_12": "870a63c7cd804d266b68afe7e5f4552fb93c2bf53f1d00fbc62c7001f2db843d",
        "id_64_pairs": "84316617ed6466502b713ece58c71c05abe7c267a144717bbe24a9abf4563589",
    },
}


def sequence_digest(ids) -> str:
    return hashlib.sha256(np.asarray(ids, dtype="<u4").tobytes()).hexdigest()


def load_natural_jsonl(path, tok, *, split="128k", cap=None):
    """Load unpadded documents and hash the exact tokens used for evaluation."""
    if cap is None:
        cap = P0_CAPS[split]
    documents = []
    with Path(path).open() as source:
        for line in source:
            if not line.strip():
                continue
            doc = json.loads(line)
            ids = doc.get("ids")
            if ids is None:
                ids = tok.encode(doc["text"], add_special_tokens=False)
            ids = ids[:cap]
            documents.append(dict(doc_id=doc["doc_id"], domain=doc["domain"], source=doc["source"],
                                  split=split, ids=ids, length=len(ids),
                                  digest=sequence_digest(ids)))
    return documents


def dataset_fingerprint(sequences) -> str:
    digests = "".join(sequence_digest(ids) for ids in sequences)
    return hashlib.sha256(digests.encode("ascii")).hexdigest()


def verify_p0_fingerprint(family, split, sequences) -> str:
    actual = dataset_fingerprint(sequences)
    if actual != P0_FINGERPRINTS.get(family, {}).get(split):
        raise ValueError(f"P0 fingerprint mismatch for {family}/{split}: {actual}")
    return actual


def _chat_text(tok, doc):
    messages = [{k: v for k, v in m.items() if v} for m in doc["messages"]]
    for message in messages:
        if "tool_calls" not in message:
            continue
        message["tool_calls"] = deepcopy(message["tool_calls"])
        for call in message["tool_calls"]:
            fn = call["function"]
            if isinstance(fn.get("arguments"), str):
                fn["arguments"] = json.loads(fn["arguments"])
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)


def build_p0_natural_split(root, tok, split, *, family="qwen", verify=True):
    """Read each shard once, then return unpadded single documents in manifest order."""
    manifest = P0_NATURAL_MANIFEST[split]
    wanted = defaultdict(dict)
    for item in manifest:
        wanted[item["path"]][item["row"]] = item["source"]
    samples = {}
    for path, rows in wanted.items():
        columns = ["untruncated_content", "category"] if path == _EVAL else ["messages"]
        for i, doc in enumerate(records(Path(root) / path, columns)):
            if i not in rows:
                continue
            if path == _EVAL:
                if doc["category"] != rows[i]:
                    raise ValueError(f"Unexpected category at {path} row {i}")
                text = doc["untruncated_content"]
            else:
                text = _chat_text(tok, doc)
            samples[path, i] = tok.encode(text, add_special_tokens=False)[:P0_CAPS[split]]
            if i == max(rows):
                break
    data = []
    for item in manifest:
        ids = samples[item["path"], item["row"]]
        data.append(dict(**item, split=split, doc_id=f"{item['source']}/{item['row']}",
                         ids=ids, length=len(ids), digest=sequence_digest(ids)))
    if verify:
        verify_p0_fingerprint(family, split, (r["ids"] for r in data))
    return data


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


def _lookup(tok, length, sample):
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
    ends = []
    for i, record in enumerate(records):
        prompt += padding[gap * i // 32:gap * (i + 1) // 32] + record
        ends.append(len(prompt))
    prompt += end
    options = [encode(" " + c) for c in "ABCDEFGH"]
    assert len(prompt) == length and all(len(x) == 1 for x in options)
    return prompt, [x[0] for x in options], labels, target, ends, records


def lookup(tok, length, sample):
    prompt, options, labels, target, _, _ = _lookup(tok, length, sample)
    return prompt, options, ord(labels[target]) - ord("A"), target


def paired_lookup_prompts(tok, length=32768, *, start_sample=1000, per_cell=2):
    """The target is always the first swapped position, even if it occurs later."""
    counts, pairs = Counter(), []
    sample = start_sample
    while len(pairs) < 4 * 8 * per_cell * 2:
        orig, options, labels, depth, ends, records = _lookup(tok, length, sample)
        label = ord(labels[depth]) - ord("A")
        cell = depth, label
        if counts[cell] < per_cell:
            other = (label + (1 if counts[cell] % 2 == 0 else -1)) % 8
            partner = labels.index(chr(ord("A") + other))
            a = ends[depth] - 1 - records[depth][::-1].index(options[label])
            b = ends[partner] - 1 - records[partner][::-1].index(options[other])
            swap = orig.copy()
            swap[a], swap[b] = swap[b], swap[a]
            assert len(orig) == len(swap) == length and Counter(orig) == Counter(swap)
            assert set(np.flatnonzero(np.not_equal(orig, swap))) == {a, b} and a != b
            for variant, prompt, answer in (("orig", orig, label), ("swap", swap, other)):
                pairs.append(dict(cluster_id=sample, sample=sample, depth=depth,
                                  variant=variant, prompt=prompt, options=options,
                                  label=answer, swapped_positions=(a, b)))
            counts[cell] += 1
        sample += 1
    return pairs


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
            text = _chat_text(tok, doc)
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
    parser.add_argument("--p0-split", choices=(*P0_NATURAL_MANIFEST, "id_64_pairs"))
    parser.add_argument("--family", choices=P0_FINGERPRINTS, default="qwen")
    parser.add_argument("--long", action="store_true")
    parser.add_argument("--web", action="store_true")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--packed", type=Path)
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model)
    if args.p0_split:
        if args.p0_split == "id_64_pairs":
            data = paired_lookup_prompts(tok)
            verify_p0_fingerprint(args.family, args.p0_split, (r["prompt"] for r in data))
        else:
            data = build_p0_natural_split(args.datasets, tok, args.p0_split, family=args.family)
        with args.out.open("x") as file:
            for item in data:
                print(json.dumps(item), file=file)
        print(args.p0_split, len(data), P0_FINGERPRINTS[args.family][args.p0_split])
        return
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
