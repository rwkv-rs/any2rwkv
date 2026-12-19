"""Validate saved observations and compute paired estimates for the paper."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def interval(values, seed=20270104):
    values = np.asarray(values, dtype=float)
    idx = np.random.default_rng(seed).integers(len(values), size=(10000, len(values)))
    lo, hi = np.quantile(values[idx].mean(1), [0.025, 0.975])
    return f"{values.mean():.5f} [{lo:.5f}, {hi:.5f}]"


def certificate(rows):
    grouped = defaultdict(list)
    for row in rows:
        for layer in row["layers"]:
            grouped[layer["layer"]].append(layer)
    stats = []
    for layer, data in sorted(grouped.items()):
        sums = {k: np.sum([d[k] for d in data], axis=0) for k in data[0] if k != "layer"}
        values = {k: v / sums["energy"] for k, v in sums.items()}
        assert values["p"][0] <= values["p"][1] and values["m"][0] <= values["m"][1]
        np.testing.assert_allclose(
            values["mass"] + values["content"] + values["interaction"], values["joint"],
            rtol=1e-5,
        )
        stats.append(np.r_[values["p"], values["m"], values["err_p"], values["err_r_at_u"],
                           values["mass"], values["content"], values["interaction"],
                           values["joint"]])
        print(layer, stats[-1].round(4))
    print("Mean lower/upper p, lower/upper m, positive, signed at u, mass, content, cross, joint")
    print(np.mean(stats, axis=0).round(5))
    if "free" in rows[0]["layers"][0]:
        ratios = []
        for layer, data in sorted(grouped.items()):
            e = sum(d["energy"] for d in data)
            values = np.r_[np.sum([d["free"] for d in data], 0) / e,
                           sum(d["true_mass"] for d in data) / e,
                           np.mean([d["true_mass_ratio"] for d in data]),
                           np.mean([d["effective_mass_ratio"] for d in data])]
            ratios.append(values)
            print("Free", layer, values.round(5))
        print("Free lower/upper, true mass error, m, u", np.mean(ratios, 0).round(5))


def paired(rows, task):
    modes = defaultdict(dict)
    for r in rows:
        assert r["index"] not in modes[r["mode"]]
        modes[r["mode"]][r["index"]] = r
    n = len(modes["dual"])
    assert all(set(d) == set(range(n)) for d in modes.values())
    print("Pairs", n)

    def series(mode, key):
        return np.asarray([modes[mode][i][key] for i in range(n)])

    if task == "lookup":
        acc = {m: (series(m, "label") == series(m, "choice")).astype(float) for m in modes}
        for m, scores in acc.items():
            np.testing.assert_array_equal(series(m, "label"), series("dual", "label"))
            print(m, scores.sum(), scores.mean(), "near/far", scores[3::4].mean(),
                  scores.reshape(-1, 4)[:, :3].mean(), "diff from dual",
                  interval(scores - acc["dual"]))
        return
    reference = series("dual", "kl")
    teacher = series("dual", "teacher_nll")
    print("Teacher NLL", teacher.mean())
    if "both" in modes:
        prefix = series("dual", "prefix")
        for m in ("slots", "both", "mass", "content", "signed_at_u", "positive_at_u"):
            np.testing.assert_array_equal(prefix, series(m, "prefix"))
        print("Before first eviction, mean / median KL", prefix.mean(), np.median(prefix))
        if n == 32:
            top = np.sort(reference.argsort()[-3:])
            joint = series("both", "kl")
            print("Highest dual KL", top, "prefix", prefix[top], "joint", joint[top],
                  "share of joint", joint[top].sum() / joint.sum())
    if "larger" in modes:
        groups = {"all": np.arange(n)}
        if len(modes["dual"][0].get("segments", [])) != 8:
            groups.update(math=np.arange(0, n, 2), mixed=np.arange(1, n, 2))
            if n == 32:
                groups["without largest three dual KL"] = np.argsort(reference)[:-3]
        for name, ix in groups.items():
            print("Group", name, len(ix))
            for m in ("original", "dual", "larger"):
                scores = teacher if m == "original" else series(m, "nll")
                kl = np.zeros(n) if m == "original" else series(m, "kl")
                print("  ", m, "KL", round(kl[ix].mean(), 5),
                      "NLL mean / median", round(scores[ix].mean(), 5),
                      round(np.median(scores[ix]), 5), "dual minus policy",
                      interval(series("dual", "nll")[ix] - scores[ix]))
    for m in modes:
        kl = series(m, "kl")
        np.testing.assert_allclose(series(m, "teacher_nll"), series("dual", "teacher_nll"))
        print(m, "KL", round(kl.mean(), 6), "median", round(np.median(kl), 5),
              "NLL", round(series(m, "nll").mean(), 5),
              "tail", round(series(m, "tail").mean(), 5),
              "wins", (kl < reference).sum(), "diff from dual", interval(kl - reference))
        if "segments" in modes[m][0] and len(modes[m][0]["segments"]) == 8:
            positions = series(m, "segments").mean(0)
            print("By position", positions[:2], positions[2:4].mean(), positions[4:].mean())
        else:
            print("Math and mixed text", kl[::2].mean(), kl[1::2].mean())


def summarize(path):
    groups = defaultdict(list)
    budget = None
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["task"] == "budget":
            assert budget is None or budget == row["budget"]
            budget = row["budget"]
        else:
            groups[row["task"], row.get("length", 0)].append(row)
    print(path.name, {k: budget[k] for k in ("per_layer", "window", "slots", "total")})
    parts = budget["components"]
    per_layer = budget["per_layer"]
    matrices = 2 * 256 * parts["pos_z"]
    shift = per_layer - matrices - sum(parts.values())
    controls = sum(v for k, v in parts.items() if k.endswith(("_lr", "_raw")))
    metadata = sum(v for k, v in parts.items() if k.endswith(("_pos", "_sal", "_score")))
    keys = 1412 * budget["pair"]
    assert per_layer == keys + controls + matrices + shift + metadata + parts["pos_z"]
    print("KV, matrices, controls, positions/scores, normalizer, shift",
          keys, matrices, controls, metadata, parts["pos_z"], shift)
    for (task, length), data in sorted(groups.items()):
        print(task, length)
        if task in ("kl", "lookup"):
            paired(data, task)
        elif task == "certificate":
            assert sorted(r["index"] for r in data) == list(range(len(data)))
            certificate(data)
        elif task == "profile":
            for r in data:
                print(r["mode"], "MiB cache/live/peak", round(r["total"] / 2**20, 2),
                      round(r["live"] / 2**20, 2), round(r["peak"] / 2**20, 2),
                      "ms, tok/s", round(r["prefill_ms"], 2), round(r["tok_s"], 2))
                copies = r["batch"] * budget["layers"]
                assert r["backbone"] == r["batch"] * budget["backbone"]
                if r["mode"] == "original":
                    assert r["attention"] == length * budget["pair"] * copies
                    continue
                assert r["final"] == r["total"]
                assert 0 <= 1 - r["attention"] / (budget["attention"] * r["batch"]) < .001
                if r["mode"] == "dual":
                    assert r["attention"] == copies * per_layer
                    continue
                selected = r["mode"] == "larger"
                count = 1024 + budget["slots"] if selected else budget["window"]
                cost = budget["pair"] + (budget["score"] if selected else 0)
                compact = 8 + 4 * budget["pair"] + count * cost
                assert r["attention"] == copies * compact
                assert compact <= per_layer < compact + cost


def mixture_ties(sources, differences):
    traces = sources == "math"
    groups = [sources == name for name in np.unique(sources[~traces])]
    rng = np.random.default_rng(20270104)
    draws = [rng.choice(np.flatnonzero(mask), (10000, mask.sum())) for mask in [traces, *groups]]
    other = np.concatenate(draws[1:], axis=1)
    for metric, diff in differences.items():
        a, b = diff[traces].mean(), diff[~traces].mean()
        x, y = diff[draws[0]].mean(1), diff[other].mean(1)
        assert (x > 0).all() and (y < 0).all()
        print(metric, "KV minus state", interval(diff), "group gaps", a, b,
              "trace share at tie", -b / (a - b), np.quantile(-y / (x - y), [0.025, 0.975]))


def source_sensitivity(sources, extra, gaps, nll):
    wins = gaps < 0
    assert (np.diff(gaps, axis=1) < 0).all() and wins[:, -1].all()
    first = np.array(extra)[wins.argmax(axis=1)]
    traces = sources == "math"
    print("Extra keys", extra)
    for name, mask in (("Traces", traces), ("Papers/code", ~traces)):
        print(name, "KV wins", wins[mask].sum(0), "median first win", np.median(first[mask]))
    for name in np.unique(sources):
        mask = sources == name
        print(name, "mean KL gaps", gaps[mask].mean(0).round(6), "KV wins", wins[mask].sum(0))
    mixture_ties(sources, {"+160 KL": gaps[:, extra.index(160)], "+160 NLL": nll})


def matched_sweep(full, grid):
    def scores(path):
        data = [json.loads(line) for line in path.read_text().splitlines()]
        return {(r["index"], r["mode"]): r for r in data if r["task"] == "kl"}

    main, sweep = scores(full), scores(grid)
    indices = sorted(i for i, mode in sweep if mode == "dual")
    for i in indices:
        for metric in ("kl", "nll", "teacher_nll"):
            assert main[i, "dual"][metric] == sweep[i, "dual"][metric]
    print("Matched sweep", grid.name, len(indices))
    budget = json.loads(full.read_text().splitlines()[0])["budget"]
    reference = np.array([main[i, "dual"]["kl"] for i in indices])
    extra, gaps = [], []
    sizes = sorted({int(mode[5:]) for _, mode in sweep if mode.startswith("keep-")})
    for mode in ("slots", *(f"keep-{n}" for n in sizes), "larger"):
        source = sweep if mode.startswith("keep-") else main
        selected = {"slots": 384, "larger": budget["slots"]}.get(mode)
        if selected is None:
            selected = int(mode[5:])
        used = 8 + 4 * budget["pair"] + (1024 + selected) * (budget["pair"] + budget["score"])
        kl = np.array([source[i, mode]["kl"] for i in indices])
        extra.append(selected - 384)
        gaps.append(kl - reference)
        print(mode, "mean KL", round(kl.mean(), 5), "dual", round(reference.mean(), 5),
              "percent bytes", round(100 * used / budget["per_layer"], 3),
              "KL ratio", round(kl.mean() / reference.mean(), 4),
              "minus dual", interval(kl - reference))
    if grid.name == "near2.jsonl":
        docs = json.loads(grid.with_name("documents.json").read_text())["heldout"]
        sources = np.array([docs[i]["source"] for i in indices])
        nll = np.array([sweep[i, "keep-544"]["nll"] - main[i, "dual"]["nll"] for i in indices])
        source_sensitivity(sources, extra, np.stack(gaps, axis=1), nll)


def alignment(report):
    stages = json.loads(report.read_text())
    for stage in stages:
        assert stage["validation_sequences"] == 128 and stage["training_context_length"] == 8192
        assert not stage["freeze_gqa_recall"]
        values = {item["step"]: item["kl"] for item in stage["history"]}
        assert values[stage["best_step"]] == stage["validation_kl_after"]
        for item in stage["history"]:
            np.testing.assert_allclose(np.mean([x["kl"] for x in item["kl_by_position"]]),
                                       item["kl"], rtol=1e-6)
        print(stage["model"], "M", stage["slots"], "initial", stage["validation_kl_before"],
              values, "chosen", stage["best_step"])


def drift(report):
    check, *rows = json.loads(report.read_text())
    assert check == dict(verified=True, converted=16, attention="sdpa")
    if report.name == "drift27gpu.json":
        study = report.with_name("kl27.jsonl")
        joint = {r["index"]: r for r in map(json.loads, study.read_text().splitlines())
                 if r.get("mode") == "both"}
        assert len(rows) == 12
        for r in rows:
            if r["mode"] == "split":
                assert all(r[k] == joint[r["index"]][k] for k in ("kl", "prefix"))
    for row in rows:
        print(row["index"], row["mode"], "KL", row["kl"], "prefix", row["prefix"])
        if row["mode"] == "native":
            assert row["identical"] and row["kl"] == row["prefix"] == 0
        elif row["mode"] == "split":
            traces = row["checks"]
            assert len(traces) == check["converted"]
            print("Maximum discrepancy", np.max([t["reconstruction_max"] for t in traces], 0),
                  "fraction changed by rounding", np.mean([t["gate_changes"] for t in traces]))


def generation(report):
    data = defaultdict(lambda: defaultdict(dict))
    for line in report.read_text().splitlines():
        row = json.loads(line)
        values = data[row["task"]][row["mode"]]
        assert row["index"] not in values
        values[row["index"]] = row
    assert set(data) == {"hotpotqa", "passage_retrieval_en"}
    for task, models in data.items():
        assert set(models) == {"original", "slots", "dual", "window", "larger"}
        dual = models["dual"]
        n = len(dual)
        assert sorted(dual) == list(range(n))
        lengths = [r["length"] for r in dual.values()]
        assert min(lengths) >= 8192 and max(lengths) <= 16384
        assert len({r["digest"] for r in dual.values()}) == n
        print(report.name, task, n, "mean tokens", np.mean(lengths))
        for name, examples in models.items():
            assert examples.keys() == dual.keys()
            diff = []
            for i, row in sorted(examples.items()):
                for field in ("digest", "row", "length"):
                    assert row[field] == dual[i][field]
                assert 0 <= row["score"] <= 1
                diff.append(row["score"] - dual[i]["score"])
            diff = np.asarray(diff)
            print(name, "score", np.mean([r["score"] for r in examples.values()]),
                  "win / loss", (diff > 0).sum(), (diff < 0).sum(), "minus dual", interval(diff))


def shared_states(report):
    fit = json.loads(report.with_name("fit.json").read_text())
    for erase, count in ((True, 16), (False, 16), (True, 8)):
        subset = [r for r in fit if r["erase"] == erase and r["train"] == count]
        assert [r["layer"] for r in subset] == list(range(3, 24, 4))
        print("Erase", erase, "train", count, "validation, BF16, calibrated",
              np.mean([[dict(r["history"])[r["chosen"]], r["bf16"], r["calibrated"]]
                       for r in subset], 0))
    training = json.loads(report.with_name("align.json").read_text())
    calibration = json.loads(report.with_name("calibration.json").read_text())
    fit_ids = {r["sha256"] for r in calibration}
    packed = json.loads(report.with_name("packed.json").read_text())
    assert len(packed) == 52
    assert len({tuple(doc) for r in packed for doc in r["records"]}) == 81
    assert {(r["split"], r["row"], r["sha256"]) for r in packed} == {
        (r["split"], r["row"], r["sha256"]) for r in calibration + training
    }
    steps = [r for r in training if r["split"] == "train"]
    assert [r["step"] for r in steps] == list(range(32))
    assert all(np.isfinite(r["norm"]) and r["norm"] > 0 for r in steps)
    assert len({r["sha256"] for r in training}) == 34
    assert all(r["sha256"] not in fit_ids for r in training)
    for before, after in zip(training[:2], training[-2:], strict=True):
        assert before["split"] == after["split"] == "val"
        assert before["sha256"] == after["sha256"]
        print("KL alignment monitor", before["row"], before["kl"], after["kl"])
    modes = defaultdict(dict)
    end_to_end = json.loads(report.with_name("aligned.json").read_text())
    for row in json.loads(report.read_text()) + end_to_end:
        mode, i = row["mode"], row["index"]
        assert i not in modes[mode]
        modes[mode][i] = row
        extra = 65536
        if mode.startswith("keep-"):
            extra = 2056 * (int(mode[5:]) - 384)
        if mode == "extend":
            extra = 32 * 2056
        assert row["per_layer"] == 8 + 4 * 2048 + 1408 * 2056 + extra
    base = modes["signed"]
    primary = ("signed", "signed-kl", "keep-384", "keep-415", "keep-417")
    controls = ("signed-8", "additive", "keep-416", "extend")
    n = len(base)
    assert set(modes) == set(primary + controls)
    for name in primary + controls:
        assert set(modes[name]) == set(range(n if name in primary else 8))
    dual = json.loads(report.with_name("dual.json").read_text())
    assert [r["index"] for r in dual] == list(range(n))
    assert all(r["mode"] == "dual" for r in dual)
    modes["dual"] = {r["index"]: r for r in dual}
    for count in sorted({8, len(dual)}):
        print("Full dual on first", count, "documents")
        for mode in ("keep-384", "keep-417"):
            diff = np.array([modes[mode][r["index"]]["kl"] - r["kl"] for r in dual[:count]])
            print(mode, "minus dual", interval(diff), "dual wins", (diff > 0).sum())
    for r in json.loads((report.parent.parent / "cpu33.json").read_text()):
        if r["mode"] in modes:
            match = modes[r["mode"]][r["index"]]
            for key in ("kl", "prefix", "nll", "teacher_nll"):
                np.testing.assert_allclose(match[key], r[key])
    splits = [("initial", range(8), primary + controls + ("dual",))]
    primary += ("dual",)
    splits.extend([("additional", range(8, n), primary), ("combined", range(n), primary)])
    for group, order, names in splits:
        print(group, "pairs", len(order))
        for name in names:
            samples = modes[name]
            np.testing.assert_allclose([samples[i]["teacher_nll"] for i in order],
                                       [base[i]["teacher_nll"] for i in order])
            diff = np.array([samples[i]["kl"] - base[i]["kl"] for i in order])
            print(name, "KL / NLL",
                  np.mean([[samples[i]["kl"], samples[i]["nll"]] for i in order], 0),
                  "wins", (diff < 0).sum(), "minus signed", interval(diff))
            if group == "combined":
                print("  Math and other", interval(diff[::2]), interval(diff[1::2]))
                nll = [samples[i]["nll"] - base[i]["nll"] for i in order]
                print("  NLL minus signed", interval(nll))
                aligned = modes["signed-kl"]
                gap = np.array([samples[i]["kl"] - aligned[i]["kl"] for i in order])
                print("  KL minus aligned", interval(gap), "wins", (gap < 0).sum(),
                      "math and other", interval(gap[::2]), interval(gap[1::2]))
    for name in ("dual", "signed", "signed-kl"):
        np.testing.assert_array_equal([modes[name][i]["prefix"] for i in range(n)],
                                      [modes["keep-384"][i]["prefix"] for i in range(n)])


def replication(report):
    rows = json.loads(report.read_text())
    manifest = json.loads((report.parent.parent / "documents.json").read_text())["heldout"]
    web = json.loads(report.with_name("web.json").read_text())
    training = json.loads(report.with_name("webfit.json").read_text())
    reference = json.loads(report.with_name("align.json").read_text())
    assert len(training) == len(reference) == 36
    assert len(web) == len({r["sha256"] for r in web}) == 32
    assert not {r["sha256"] for r in web}.intersection(r["sha256"] for r in reference)
    for i in (0, 1, -2, -1):
        for field in ("split", "step", "row", "sha256"):
            assert training[i][field] == reference[i][field]
    assert [r["kl"] for r in training[:2]] == [r["kl"] for r in reference[:2]]
    steps = training[2:-2]
    assert sorted(r["row"] for r in steps) == list(range(32))
    for step, row in enumerate(steps):
        assert row["split"] == "train" and row["step"] == step
        assert row["sha256"] == web[row["row"]]["sha256"]
        assert np.isfinite(row["norm"]) and row["norm"] > 0
    policy = ("keep-384", "keep-415", "signed", "signed-kl")
    scores = {(r["index"], r["mode"]): r for r in rows}
    assert len(scores) == len(rows) == 96 * len(policy)
    web_eval = json.loads(report.with_name("webtest.json").read_text())
    assert [r["index"] for r in web_eval] == list(range(32, 128))
    for row in web_eval:
        assert row["mode"] == "signed-web"
        scores[row["index"], "signed-web"] = row
    policy += ("signed-web",)
    for i in range(32, 128):
        samples = [scores[i, name] for name in policy]
        assert len({r["teacher_nll"] for r in samples}) == 1
        assert len({samples[j]["prefix"] for j in (0, 2, 3, 4)}) == 1
        assert [r["per_layer"] for r in samples] == [2903048, 2966784] + [2968584] * 3
    groups = {"all": range(32, 128), "math": range(32, 128, 2), "other": range(33, 128, 2)}
    assert all(manifest[i]["source"] == "math" for i in groups["math"])
    for i in groups["other"]:
        groups.setdefault(manifest[i]["source"], []).append(i)
    sources = np.array([manifest[i]["source"] for i in groups["all"]])
    gaps = {}
    for metric in ("kl", "nll"):
        kv, trace, web = (np.array([scores[i, name][metric] for i in groups["all"]])
                          for name in ("keep-415", "signed-kl", "signed-web"))
        gaps[metric] = kv - trace
        for source in np.unique(sources):
            mask = sources == source
            print(source, metric, "trace minus KV, web minus KV, web minus weighted mean",
                  *[v[mask].mean() for v in (trace - kv, web - kv, web - (trace + 3 * kv) / 4)])
    mixture_ties(sources, gaps)
    for group, order in groups.items():
        print("Extension", group, len(order))
        print("Teacher NLL", np.mean([scores[i, "signed"]["teacher_nll"] for i in order]))
        for name in policy:
            values = [scores[i, name] for i in order]
            kl = np.array([r["kl"] for r in values])
            nll = np.array([r["nll"] for r in values])
            gap = kl - [scores[i, "signed-kl"]["kl"] for i in order]
            print(name, "KL", kl.mean(), "NLL", nll.mean(), "minus aligned",
                  interval(gap), "aligned wins", (gap > 0).sum())
        print("Paired NLL, exact minus aligned", interval(
            [scores[i, "keep-415"]["nll"] - scores[i, "signed-kl"]["nll"] for i in order]
        ))
        for name in ("keep-415", "signed"):
            diff = np.array([scores[i, name]["kl"] - scores[i, "signed-web"]["kl"]
                             for i in order])
            print(name, "KL minus web", interval(diff), "web wins", (diff > 0).sum())



def micro_results(path, manifest_path=None):
    """Compare per-document scores. Use archived controls only for the legacy 8K run."""
    data = json.loads(path.read_text())
    rows = data["rows"]
    long = "seg_kls" in rows[0]
    manifest = json.loads((manifest_path or path.parent.parent / "documents.json").read_text())
    indices = range(24) if long else range(32, 128)
    docs = manifest["long" if long else "heldout"]
    controls = {"keep-384", "keep-415", "signed-kl"}
    modes = {"less-pos", "micro-ortho"}
    if long:
        modes |= {"signed-kl-clamp", "less-pos-clamp", "micro-ortho-clamp"}
    else:
        modes |= {"m0-w1024", "m0-w1056", "m0-m27", "m0-micro"}
    cross_run = not any(r["mode"] in controls for r in rows)
    if cross_run:
        assert not long
        archive = json.loads(path.with_name("replication.json").read_text())
        rows = rows + [r for r in archive if r["mode"] in controls]
    scores = {(r["index"], r["mode"]): r for r in rows}
    assert len(scores) == len(rows)
    assert set(scores) == {(i, mode) for i in indices for mode in modes | controls}
    for i in indices:
        for group in ([modes, controls] if cross_run else [modes | controls]):
            assert len({scores[i, m]["teacher_nll"] for m in group}) == 1
        for m in modes | controls:
            r = scores[i, m]
            assert np.isfinite([r["kl"], r["nll"], r["teacher_nll"]]).all()
            if long:
                seg = r["seg_kls"]
                full = sum(seg[k] * w for k, w in
                           zip(("0-4K", "4-8K", "8-16K", "16-32K"), (1, 1, 2, 4), strict=True))
                np.testing.assert_allclose(full / 8, r["kl"], atol=1e-7)
            elif "source" in r:
                assert r["source"] == docs[i]["source"]

    def values(mode, ids, metric="kl"):
        subset = [scores[i, mode] for i in ids]
        return np.array([r[metric] if metric in r else r["seg_kls"][metric] for r in subset])

    def compare(ids, mode, control="keep-415", metric="kl", base="keep-384"):
        x, y, z = (values(m, ids, metric) for m in (mode, control, base))
        gain = (z - y).mean()
        ratio = (z - x).mean() / gain if gain > 0 else None
        print(len(ids), metric, mode, "vs", control, f"{x.mean():.5f} {y.mean():.5f}",
              "delta", interval(x - y), "wins", (x < y).sum(),
              "R", f"{ratio:.3f}" if ratio is not None and control in
              ("keep-415", "m0-w1056") and metric != "nll" else "-")

    model = "micro-ortho-clamp" if long else "micro-ortho"
    print(path.name, "cross-run" if cross_run else "same run")
    for mode in sorted(modes | controls):
        print(mode, "KL, NLL", *(f"{values(mode, indices, k).mean():.5f}" for k in ("kl", "nll")))
    compare(indices, model)
    compare(indices, model, metric="nll")
    compare(indices, model, "less-pos")
    compare(indices, model, "signed-kl-clamp" if long else "signed-kl")
    if long:
        for mode in ("micro-ortho", "less-pos", "less-pos-clamp", "signed-kl-clamp"):
            compare(indices, mode)
        compare(indices, model, "micro-ortho")
        for segment in ("0-4K", "4-8K", "8-16K", "16-32K"):
            compare(indices, model, metric=segment)
        print("Excluding long documents 0-5 used during development")
        compare(range(6, 24), model)
        compare(range(6, 24), model, "less-pos")
        compare(range(6, 24), model, "micro-ortho")
        return

    if cross_run:
        for metric in ("teacher_nll", "prefix"):
            gap = values(model, indices, metric) - values("keep-384", indices, metric)
            print(metric, "mean and maximum absolute discrepancy", abs(gap).mean(), abs(gap).max())
    for subset in (list(indices), range(32, 128, 2), range(33, 128, 2)):
        if len(subset) < 96:
            assert all((docs[i]["source"] == "math") == (i % 2 == 0) for i in subset)
            compare(subset, model)
        compare(subset, "m0-micro", "m0-w1056", base="m0-w1024")
        compare(subset, "m0-micro", "m0-m27", base="m0-w1024")
    for idx, check in data["fp16_checks"].items():
        for branch, mode in (("micro", model), ("less", "less-pos")):
            np.testing.assert_allclose(check[branch + "_par"], scores[int(idx), mode]["kl"])
        print("sequential FP16", idx, check)
    if "development" in data:
        dev = data["development"]
        train = {r["sha256"] for r in dev["mixed"]}
        assert len(train) == 48
        assert train.isdisjoint(r["digest"] for split in manifest.values() for r in split)
        for key in ("a0_init", "a0_fair", "micro_kda", "micro_ortho", "m0_init", "m0_micro"):
            print(key, np.mean([[v[key][k] for k in ("all", "math", "other")]
                                for v in dev["layerwise"].values()], axis=0))
        for layer, runs in dev["grouped_precision"].items():
            print(layer, "tail NMSE, FP32/BF16/FP16", np.mean([
                [r[k + "_tail"] for k in ("fp32", "bf16", "fp16")] for r in runs], axis=0))
        pilot = dev["pilot"]
        control, micro = (pilot[k] for k in ("Q1_M415_KV", "Q3_MicroOrtho_P3"))
        assert sorted(r["idx"] for r in micro) == list(range(8, 40))
        assert [r["idx"] for r in micro] == [r["idx"] for r in control]
        diff = np.array([m["kl"] - k["kl"] for m, k in zip(micro, control, strict=True)])
        print("32-document same-run pilot", interval(diff), "wins", (diff < 0).sum())
        print("Excluding overlapping pilot documents 32-39")
        compare(range(40, 128), model)


if __name__ == "__main__":
    paths = [Path(name) for name in sys.argv[1:]]
    for path in paths:
        if path.name in ("drift27.json", "drift27full.json", "drift27gpu.json"):
            drift(path)
        elif path.name.startswith("generate"):
            generation(path)
        elif path.name == "alignment.json":
            alignment(path)
        elif path.name.startswith("micro_"):
            micro_results(path)
        elif path.name == "replication.json":
            replication(path)
        elif path.name == "scores.json":
            shared_states(path)
        else:
            summarize(path)
    for size in ("2", "27"):
        for grid in (p for p in paths if p.name in (f"grid{size}.jsonl", f"near{size}.jsonl")):
            full = grid.with_name(f"kl{size}.jsonl")
            if full in paths:
                matched_sweep(full, grid)
