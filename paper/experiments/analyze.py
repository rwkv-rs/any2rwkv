"""Validate saved observations and compute paired estimates for the paper."""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

P0_MAX_EXTRA_SLOTS = 415 - 384
P0_SHARED_START = 4 + 1024 + 415
# FP16 state buys rank / 2 raw KV slots, less one for the salience scores.
P0_EXTRA_SLOTS = {64: P0_MAX_EXTRA_SLOTS, 128: 63, 256: 127}


def _cot_id(row):
    return str(row["cluster_id"] if "cluster_id" in row else row["doc_id"])


def summarize_cot_buckets(rows, *, eviction_start=P0_SHARED_START,
                          teacher_lengths: dict[str, int] | None = None):
    """Use teacher exposure when available, otherwise keep the original total-length cuts."""
    def summary(subset):
        hits = [r["correct"] for r in subset]
        return dict(count=len(hits), accuracy=float(np.mean(hits)) if hits else None)

    if teacher_lengths is not None:
        lengths = {str(key): length for key, length in teacher_lengths.items()}
        exposure = [(r, lengths[_cot_id(r)] - eviction_start) for r in rows
                    if _cot_id(r) in lengths]
        return dict(
            all=summary(rows),
            no_eviction=summary(r for r, n in exposure if n <= 0),
            evicted_any=summary(r for r, n in exposure if n > 0),
            evicted_2k=summary(r for r, n in exposure if n >= 2048),
            evicted_4k=summary(r for r, n in exposure if n >= 4096),
        )
    return dict(
        all=summary(rows),
        no_eviction=summary(r for r in rows if r["total_tokens"] <= eviction_start),
        evicted_any=summary(r for r in rows if r["total_tokens"] > eviction_start),
        evicted_2k=summary(r for r in rows if r["total_tokens"] > max(eviction_start, 2048)),
        evicted_4k=summary(r for r in rows if r["total_tokens"] > max(eviction_start, 4096)),
    )


def p0_token_metrics(kl_per_tok, nll_per_tok, teacher_nll_per_tok, *, shared_start=P0_SHARED_START):
    """KL includes the last prediction. NLL excludes only the document's last position."""
    kl, nll, teacher = (np.asarray(x, dtype=float).reshape(-1) for x in
                        (kl_per_tok, nll_per_tok, teacher_nll_per_tok))
    length = len(kl)
    if len(nll) != length or len(teacher) != length:
        raise ValueError("Expected one KL and two NLL values per position")

    def mean(x):
        return float(x.mean()) if len(x) else None

    def metrics(lo, hi):
        end = min(hi, length - 1)
        return dict(kl=mean(kl[lo:hi]), nll=mean(nll[lo:end]), teacher_nll=mean(teacher[lo:end]))

    return dict(**metrics(0, length), segments={
        "first_8k": metrics(0, 8192), "shared_eviction": metrics(shared_start, length),
        "last_half": metrics(length // 2, length), "first_half": metrics(0, length // 2),
    })


def stratified_paired_bootstrap(
    rows, arm_a, arm_b, metric="kl", *, strata_key="domain", doc_key="doc_id",
    seed_key="seed", n_boot=10000, seed=20270104,
):
    """Average trials within seed and seeds within document before paired resampling."""
    docs = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        arm = r["arm"]
        if arm in (arm_a, arm_b):
            key = (r[strata_key] if strata_key else "all", r[doc_key])
            docs[key][arm][r.get(seed_key)].append(float(r[metric]))
    if not docs or any(set(pair) != {arm_a, arm_b} for pair in docs.values()):
        raise ValueError(f"Incomplete pairs for {arm_a} and {arm_b}")
    strata = defaultdict(list)
    for (domain, _), pair in docs.items():
        strata[domain].append([
            np.mean([np.mean(v) for v in pair[arm].values()]) for arm in (arm_a, arm_b)
        ])

    rng = np.random.default_rng(seed)
    draws = np.zeros(n_boot)
    by_stratum = {}
    wins = ties = losses = 0
    for name, pairs in sorted(strata.items()):
        a, b = np.array(pairs).T
        diff = a - b
        if not np.isfinite(diff).all():
            raise ValueError(f"Nonfinite {metric} for {name}")
        draws += diff[rng.integers(len(diff), size=(n_boot, len(diff)))].mean(1)
        by_stratum[name] = dict(n_docs=len(a), mean_a=float(a.mean()), mean_b=float(b.mean()),
                                diff=float(diff.mean()))
        better = diff if metric in ("kl", "nll", "target_nll") else -diff
        wins += int((better < 0).sum())
        ties += int((better == 0).sum())
        losses += int((better > 0).sum())
    a, b, diff = (float(np.mean([s[k] for s in by_stratum.values()]))
                  for k in ("mean_a", "mean_b", "diff"))
    return dict(mean_a=a, mean_b=b, diff=diff, rel_change=diff / b if b else None,
                ci95=np.percentile(draws / len(strata), [2.5, 97.5]).tolist(),
                wins=wins, ties=ties, losses=losses, n_docs=len(docs), by_stratum=by_stratum)


def clustered_paired_bootstrap(
    rows, arm_a, arm_b, metric, *, cluster_key="cluster_id", strata_key="task",
    n_boot=10000, seed=20270104,
):
    """Resample original questions, retaining both ID variants and equal QA task weights."""
    rows = [r for r in rows if r["arm"] in (arm_a, arm_b)]
    if strata_key == "task" and not all("task" in r for r in rows):
        strata_key = None
    return stratified_paired_bootstrap(
        rows, arm_a, arm_b, metric, strata_key=strata_key,
        doc_key=cluster_key, n_boot=n_boot, seed=seed,
    )


def p0_decomposition_metrics(
    local, far, read, mass, gate_alpha, gate_beta=None, *, o_proj=None, out_gate=None,
):
    """Split the correction error along L and perpendicular to L before output projection."""
    import torch
    import torch.nn.functional as F

    # Form both components in FP64 before taking differences of their energies.
    local, far, read = (x.double() for x in (local, far, read))
    # Native projections are [T,H,D], whereas micro-head gates and reads have a block axis.
    if read.ndim == 4 and local.ndim == 3:
        local, far = (x.reshape_as(read) for x in (local, far))
    if local.ndim == 3 and getattr(gate_alpha, "ndim", 0) == 3 and gate_alpha.size(-1) > 1:
        blocks = gate_alpha.size(-1)
        local, far, read = (x.unflatten(-1, (blocks, -1)) for x in (local, far, read))
    if local.ndim == 4 and out_gate is not None and out_gate.ndim == 3 and out_gate.size(-1) > 1:
        out_gate = out_gate.reshape_as(local)

    def broadcast(x):
        x = torch.as_tensor(x, device=local.device, dtype=local.dtype)
        while x.ndim < local.ndim:
            x = x.unsqueeze(-1)
        return x

    alpha = broadcast(gate_alpha)
    beta = alpha if gate_beta is None else broadcast(gate_beta)
    mass = broadcast(mass)
    target, pred = mass * (far - local), beta * read - alpha * local
    direction = F.normalize(local, dim=-1)

    def along(x):
        return (x * direction).sum(-1, keepdim=True) * direction

    def project(x):
        if out_gate is not None:
            x = x * broadcast(out_gate)
        if o_proj is None:
            return x
        w = o_proj.weight if hasattr(o_proj, "weight") else o_proj
        return F.linear(x.reshape(-1, w.size(1)).float(), w.float())

    def nmse(x, y):
        return ((x - y).square().sum() / y.square().sum().clamp_min(1e-12)).item()

    pred_l, target_l = along(pred), along(target)
    pred_perp = beta * (read - along(read))
    target_perp = mass * (far - along(far))
    error = pred - target
    split_energy = (pred_l - target_l).square().sum() + (pred_perp - target_perp).square().sum()
    return dict(projected_nmse=nmse(project(pred), project(target)),
                along_l_nmse=nmse(pred_l, target_l), orthogonal_nmse=nmse(pred_perp, target_perp),
                content_cosine=F.cosine_similarity(far, read, dim=-1).mean().item(),
                decomposition_error=(error.square().sum() - split_energy).abs().item())


def _paired(rows, ref, metric, *, candidate, strata_key="domain", **opts):
    relevant = [r for r in rows if r["arm"] in (candidate, ref)]
    if not relevant or any(r.get(metric) is None for r in relevant):
        return None
    natural_metric = metric in ("kl", "nll")
    unit = "doc_id" if natural_metric else "cluster_id"
    a, b = ({(r.get(strata_key), r[unit]) for r in relevant if r["arm"] == arm}
            for arm in (candidate, ref))
    if a != b:
        return None
    if natural_metric:
        return stratified_paired_bootstrap(relevant, candidate, ref, metric, **opts)
    return clustered_paired_bootstrap(
        relevant, candidate, ref, metric, strata_key=strata_key, **opts,
    )


def _gate(details):
    states = {d["status"] for d in details.values()}
    status = next((s for s in ("fail", "missing", "inconclusive") if s in states), "pass")
    return dict(status=status if states else "missing", comparisons=details)


def _nonregression(rows, metric, controls, *, strata_key=None, **opts):
    comparisons = {}
    for ref in controls:
        stats = _paired(rows, ref, metric, strata_key=strata_key, **opts)
        status = "missing" if stats is None else ("pass" if stats["diff"] >= 0 else "fail")
        comparisons[ref] = dict(status=status, stats=stats)
    return _gate(comparisons)


def _acceptance(gates):
    unmet = {name for name, gate in gates.items() if gate["status"] != "pass"}
    return dict(accepted=not unmet, conversion_accepted=unmet <= {"kl_vs_kda"}, **gates)


def evaluate_p0_acceptance(
    report, *, candidate="rwkv384", primary_scale="scale415_fit", ppl_tol=0.005,
    n_boot=10000, seed=20270104,
):
    """Score one family. Input contains rows, qa_rows, id_rows, stability and costs.

    Natural rows carry split, domain, doc_id, arm, seed, kl and nll. QA and ID rows carry
    cluster_id, arm and f1 or correct. Stability includes nonfinite_count and byte accounting.
    """
    opts = dict(candidate=candidate, n_boot=n_boot, seed=seed)
    natural = defaultdict(list)
    for r in report.get("rows", report.get("natural_rows", [])):
        natural[r["split"].split("_")[0].lower()].append(r)
    controls = ("kv415", primary_scale)

    def kl_gate(refs):
        results = {}
        for ref in refs:
            primary = _paired(natural["32k"], ref, "kl", **opts)
            long = _paired(natural["64k"], ref, "kl", **opts)
            if primary is None or long is None:
                status = "missing"
            elif long["diff"] >= 0 or primary["ci95"][0] > 0:
                status = "fail"
            elif primary["ci95"][1] >= 0:
                status = "inconclusive"
            else:
                status = "pass"
            results[ref] = {"status": status, "32k": primary, "64k": long}
        return _gate(results)

    tolerance = math.log(1.0 + ppl_tol)
    ppl = {}
    for length in sorted((natural.keys() | {"32k", "64k"}) - {"dev"}):
        for ref in controls:
            stats = _paired(natural[length], ref, "nll", **opts)
            status = "missing"
            if stats:
                upper = stats["ci95"][1]
                # Account for cancellation in the difference of two document NLLs.
                at_limit = math.isclose(upper, tolerance, rel_tol=0, abs_tol=math.ulp(1.0))
                status = "pass" if upper <= tolerance or at_limit else "fail"
            ppl[f"{length}/{ref}"] = dict(status=status, stats=stats)

    qa = _nonregression(report.get("qa_rows", []), "f1", controls, strata_key="task", **opts)
    ids = report.get("id_rows", [])
    recall = _nonregression(ids, "correct", controls, **opts)
    # Retention is trajectory dependent, so report each arm on its own subsets.
    recall["by_retention"] = {}
    for arm in (candidate, *controls):
        subsets = {}
        for flag in ("target_retained_any_layer", "target_evicted_all_layers"):
            hits = [r["correct"] for r in ids if r["arm"] == arm and r.get(flag)]
            subsets[flag] = dict(n=len(hits), accuracy=float(np.mean(hits)) if hits else None)
        recall["by_retention"][arm] = subsets

    stability = report.get("stability", {})
    budget = stability.get("budget_bytes")
    state = stability.get("state_bytes")
    over_slots = False
    if "slot_bytes" in stability:
        slot_bytes = stability["slot_bytes"]
        slot_limit = P0_EXTRA_SLOTS[stability.get("rank", 64)]
        if budget is None:
            budget = slot_limit * slot_bytes + stability.get("spare_bytes", 0)
        # A higher-rank conversion also needs byte-matched KV controls in the plan.
        over_slots = (
            stability.get("extra_slots", 0) > slot_limit
            or (state is not None and state >= (slot_limit + 1) * slot_bytes)
            or any(d["slots"] - d.get("base_slots", 384) < slot_limit
                   for d in report.get("deployments", []) if "415" in d["arm"])
        )
    bad = stability.get("nonfinite_count")
    costs = [c if isinstance(c, dict) else vars(c) for c in report.get("costs", [])]
    if any(c.get("arm") is not None for c in costs):
        costs = [c for c in costs if c.get("arm") == candidate]
    # Stages share a conversion budget within a seed. Legacy unseeded stages form one run.
    stages = defaultdict(list)
    for cost in costs:
        stages[cost.get("seed")].append(cost["wall_seconds"])
    conversions = [math.fsum(times) for times in stages.values()]
    max_seconds = max(conversions, default=None)
    in_time = max_seconds <= 1800.0 if max_seconds is not None else None
    gpu_minutes = None
    if costs and all("gpu_minutes" in c or "gpu_count" in c for c in costs):
        gpu_minutes = math.fsum(
            c["gpu_minutes"] if "gpu_minutes" in c else c["wall_seconds"] * c["gpu_count"] / 60
            for c in costs
        )
    status = "pass"
    if ((bad is not None and bad != 0) or over_slots or in_time is False
            or (state is not None and budget is not None and not 0 <= state <= budget)):
        status = "fail"
    elif None in (budget, state, bad, in_time):
        status = "missing"
    gates = dict(
        kl_budget_win=kl_gate(("kv415", "scale415_transfer", "scale415_fit")),
        kl_vs_kda=kl_gate(("kda384",)), ppl_tolerance=dict(**_gate(ppl), threshold=tolerance),
        qa_f1_nonregression=qa, id_acc_nonregression=recall,
        stability_and_budget=dict(
            status=status, nonfinite_count=bad, state_bytes=state, budget_bytes=budget,
            wall_seconds=math.fsum(conversions) if costs else None,
            max_seed_wall_seconds=max_seconds, total_gpu_minutes=gpu_minutes,
            within_30min_budget=in_time,
        ),
    )
    return _acceptance(gates)


def _cot_gate(rows, controls, *, candidate, **opts):
    teachers = [r for r in rows if r["arm"] == "teacher"]
    teacher_lengths = None
    if teachers:
        start = teachers[0].get("eviction_start", rows[0].get("eviction_start", P0_SHARED_START))
        teacher_lengths = {_cot_id(r): r["total_tokens"] for r in teachers}
        evicted = {key for key, length in teacher_lengths.items() if length > start}
        rows = [dict(r, cluster_id=_cot_id(r)) for r in rows]
        matched = [r for r in rows if r["cluster_id"] in evicted]
    else:
        # Legacy reports selected the evicted subset on the candidate's trajectory.
        evicted = {r["cluster_id"] for r in rows
                   if r["arm"] == candidate and r["eviction_triggered"]}
        matched = [r for r in rows if r["cluster_id"] in evicted
                   and (r["arm"] != candidate or r["eviction_triggered"])]
    subsets = dict(all=rows, evicted_any=matched)
    gate = _gate({
        name: _nonregression(subset, "correct", controls, candidate=candidate, **opts)
        for name, subset in subsets.items()
    })
    gate["cohort_source"] = "teacher" if teachers else "candidate"
    gate["buckets"] = {}
    for arm in (candidate, *controls):
        arm_rows = [r for r in rows if r["arm"] == arm]
        if arm_rows:
            if not teachers:
                start = arm_rows[0].get("eviction_start", P0_SHARED_START)
            gate["buckets"][arm] = summarize_cot_buckets(
                arm_rows, eviction_start=start, teacher_lengths=teacher_lengths,
            )
    return gate


def _extrapolation_gate(report, controls, ppl, vt, **opts):
    rows = [r for r in report.get("rows", report.get("natural_rows", []))
            if r["split"].split("_")[0].lower() == "128k"]
    cand_rows = [r for r in rows if r["arm"] == opts["candidate"]]
    bad = sum(r.get("nonfinite_count", 0) + sum(
        d.get("nonfinite_count", 0) for d in r.get("diagnostics", {}).values()
    ) for r in cand_rows)
    comparisons = dict(vt_128k=vt, nonfinite=dict(
        status=("fail" if bad else "pass") if cand_rows else "missing", nonfinite_count=bad,
    ))
    for ref in controls:
        kl = _paired(rows, ref, "kl", **opts)
        status = "missing" if kl is None else ("pass" if kl["diff"] < 0 else "fail")
        comparisons[f"kl/{ref}"] = dict(status=status, stats=kl)
        # P0 already computes the NLL upper bound for every supplied natural length.
        comparisons[f"ppl/{ref}"] = ppl.get(f"128k/{ref}", dict(status="missing"))
    return _gate(comparisons)


def _sanity_gate(rows, candidate, tolerance):
    ref = next((r.get("reference_arm", "teacher") for r in rows if r["arm"] == candidate),
               "teacher")
    suites = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["arm"] in (candidate, ref):
            suites[r["suite"]][r["arm"]].append(r["score"])
    comparisons = {}
    for suite, pair in suites.items():
        if not pair[candidate] or not pair[ref]:
            comparisons[suite] = dict(status="missing")
            continue
        score, reference = (float(np.mean(pair[arm])) for arm in (candidate, ref))
        drop = (reference - score) / reference if reference else 0.0
        passed = drop <= tolerance + math.ulp(1.0)
        comparisons[suite] = dict(status="pass" if passed else "fail", score=score,
                                  reference=reference, relative_drop=drop)
    return dict(**_gate(comparisons), role="short_context_sanity", discriminative=False,
                reference_arm=ref, threshold=tolerance)


def _hardware_gate(rows, candidate, controls, max_prefill_ratio, max_decode_slowdown,
                   max_vram_ratio):
    cases = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["arm"] in (candidate, *controls):
            cases[r["prompt_length"], r["batch_size"]][r["arm"]].append(r)
    comparisons = {}
    for (length, batch), case in cases.items():
        for ref in controls:
            key = f"{length}/{batch}/{ref}"
            if not case[candidate] or not case[ref]:
                comparisons[key] = dict(status="missing")
                continue

            def ratio(metric):
                a, b = (float(np.median([r[metric] for r in case[arm]]))
                        for arm in (candidate, ref))
                return a / b if b > 0 else None

            prefill = ratio("prefill_ms")
            decode = ratio("decode_ms_per_tok")
            vram = ratio("peak_vram_bytes")
            if prefill is None or decode is None:
                status = "missing"
            elif (prefill <= max_prefill_ratio and decode <= max_decode_slowdown
                  and (vram is None or vram <= max_vram_ratio)):
                status = "pass"
            else:
                status = "fail"
            comparisons[key] = dict(status=status, prefill_ratio=prefill, decode_slowdown=decode,
                                    vram_ratio=vram)
    return _gate(comparisons)


def evaluate_tiered_acceptance(
    report, *, tier="l1", candidate="rwkv384", primary_scale="scale415_fit", ppl_tol=0.005,
    sanity_tol=0.015, max_prefill_ratio=1.15, max_decode_slowdown=1.15, max_vram_ratio=1.05,
    n_boot=10000, seed=20270104,
):
    """Extend the six P0 gates cumulatively with L1 tracking and L2 deployment checks."""
    if tier not in ("p0", "l1", "l2"):
        raise ValueError(f"Unknown evaluation tier: {tier}")
    opts = dict(candidate=candidate, n_boot=n_boot, seed=seed)
    gates = evaluate_p0_acceptance(report, primary_scale=primary_scale, ppl_tol=ppl_tol, **opts)
    gates.pop("accepted")
    gates.pop("conversion_accepted")
    controls = ("kv415", primary_scale)

    def vt(split):
        rows = [r for r in report.get("vt_rows", []) if r["split"] == split]
        return _nonregression(rows, "score", controls, **opts)

    if tier in ("l1", "l2"):
        gates["vt_32k_nonregression"] = vt("vt_32k")
    if tier == "l2":
        gates["cot_math_nonregression"] = _cot_gate(report.get("cot_rows", []), controls, **opts)
        gates["extrapolation_128k"] = _extrapolation_gate(
            report, controls, gates["ppl_tolerance"]["comparisons"], vt("vt_128k"), **opts,
        )
        gates["short_context_sanity"] = _sanity_gate(report.get("sanity_rows", []),
                                                    candidate, sanity_tol)
        gates["hardware_overhead"] = _hardware_gate(
            report.get("hardware_rows", []), candidate, controls, max_prefill_ratio,
            max_decode_slowdown, max_vram_ratio,
        )
    return dict(tier=tier, **_acceptance(gates))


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
    if "--p0" in sys.argv[1:]:
        import argparse

        parser = argparse.ArgumentParser(description="Evaluate acceptance gates for one model")
        parser.add_argument("--p0", type=Path, required=True)
        parser.add_argument("--tier", choices=("p0", "l1", "l2"), help="Defaults to legacy P0")
        parser.add_argument("--candidate", default="rwkv384")
        parser.add_argument("--primary-scale", default="scale415_fit")
        args = parser.parse_args()
        report = json.loads(args.p0.read_text())
        options = dict(candidate=args.candidate, primary_scale=args.primary_scale)
        if args.tier is None:
            verdict = evaluate_p0_acceptance(report, **options)
        else:
            verdict = evaluate_tiered_acceptance(report, tier=args.tier, **options)
        print(json.dumps(verdict, indent=2, allow_nan=False))
        sys.exit(0)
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
