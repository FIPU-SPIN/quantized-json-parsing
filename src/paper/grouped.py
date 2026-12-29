"""Significance tests that keep the four noise versions of each command together (1,200 commands, not 4,800 independent inputs).
Test: exact two-sided sign-flip test on the per-command sum of differences. With one input per command it equals the exact McNemar test.
Writes results/grouped_overall.csv (format vs BF16), results/grouped_tiers.csv (H4: Tier 1 or Tier 3 against Tiers 0 and 2,
in points with the exact test, and as share of BF16 accuracy kept with a normal approximation) and
results/grouped_ci.csv (EMR with Wilson intervals, plain and with the effective sample size). Reads only the saved outputs."""
import csv, json
from collections import defaultdict
from math import erfc
from multiprocessing import Pool
import numpy as np
from data import *


def signflip_p(d):
    d = np.abs(s := np.asarray(d, dtype=int)); obs, d = abs(int(s.sum())), d[d > 0]
    if not len(d): return 1.0
    m = int(d.sum()); p = np.zeros(2 * m + 1); p[m] = 1.0
    for k in d:
        q = np.zeros_like(p); q[k:] += 0.5 * p[:-k]; q[:-k] += 0.5 * p[k:]; p = q
    return 1.0 if obs == 0 else min(1.0, float(p[:m - obs + 1].sum() + p[m + obs:].sum()))


def wilson(p, n, z=1.959963984540054):
    c, h = (p + z * z / (2 * n)) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (c - h), 100 * (c + h)


def job(a):
    folder, engine, model = a
    def get(f):
        rows = [json.loads(x) for x in open(ROOT / f"results/{folder}/{model}/{f}__{calib_of(f)}/outputs.jsonl", encoding="utf-8")]
        prod.update({r["id"]: r["truth"]["product"] for r in rows})
        return {(r["id"], r["tier"]): int(r["flags"]["exact"]) for r in rows}
    prod = {}; ref = get("BF16"); ids = sorted(prod)
    assert len(ids) == 1200 and len(ref) == 4800, a
    M = lambda x: np.array([[x[i, t] for t in TIERS] for i in ids])  # commands x tiers
    R, over, tier, ci = M(ref), [], [], []
    for f in (GGUF if engine == "gguf" else VLLM):
        C = R if f == "BF16" else M(get(f))
        key = dict(engine=engine, folder=folder, model=model, format=f)
        e, c = C.mean(), C.mean(1)
        deff = max(1.0, c.var(ddof=1) / 1200 / (e * (1 - e) / 4800)) if 0 < e < 1 else 1.0
        (a1, b1), (a2, b2) = wilson(e, 4800), wilson(e, 4800 / deff)
        ci.append(dict(key, emr=100 * e, deff=deff, wilson_lo=a1, wilson_hi=b1, grouped_lo=a2, grouped_hi=b2))
        if f == "BF16": continue
        D = C - R; s = D.sum(1); by = defaultdict(int)
        for i, x in zip(ids, s): by[prod[i]] += int(x)
        se = 100 * s.std(ddof=1) / 4 / np.sqrt(1200); diff = 100 * D.mean()
        over.append(dict(key, diff=diff, lo=diff - 1.96 * se, hi=diff + 1.96 * se, products=len(by), p=signflip_p(s), p_product=signflip_p(list(by.values())),
                         p_single=[signflip_p(D[:, j]) for j in range(4)]))
        L = -D; q = C.mean(0) / R.mean(0); infl = (C - q * R) / R.mean(0)  # share of BF16 accuracy kept per tier, and its per-command influence
        for j in (1, 3):  # loss in tier j minus the mean loss in tiers 0 and 2
            x = 2 * L[:, j] - L[:, 0] - L[:, 2]
            w = np.array([-.5, 0, -.5, 0]); w[j] = 1; se = (infl @ w).std(ddof=1) / np.sqrt(1200)
            tier.append(dict(key, tier=TIERS[j], loss=100 * L[:, j].mean(), loss_0_2=100 * L[:, [0, 2]].mean(), extra=50 * x.mean(), p=signflip_p(x),
                             kept_extra=100 * float(q @ w), p_kept=erfc(abs(float(q @ w)) / se / 2**.5) if se else 1.0))
    return over, tier, ci


def holm(rows, col, group):
    fam = defaultdict(list)
    for r in rows: fam[group(r)].append(r)
    for g in fam.values():
        worst = 0.0
        for k, r in enumerate(sorted(g, key=lambda r: r[col])):
            worst = max(worst, min(1.0, r[col] * (len(g) - k))); r[col + "_holm"] = worst
    return {k: len(g) for k, g in fam.items()}


if __name__ == "__main__":
    F = [("base", "gguf"), ("base-vllm", "vllm")] + [(f"lora{v}-seed{s}", e) for s in SEEDS for v, e in (("", "gguf"), ("-vllm", "vllm"))]
    with Pool(12) as p: parts = p.map(job, [(f, e, m) for f, e in F for m in MODELS], chunksize=1)
    over, tier, ci = ([r for x in parts for r in x[i]] for i in range(3))
    # check against the existing McNemar file: same differences, and identical p-values within a single tier
    old = {(r["folder"], r["model"], r["format"], r["tier"]): r for r in csv.DictReader(open(ROOT / "results/mcnemar.csv"))}
    for r in over:
        k = r["folder"], r["model"], r["format"]
        assert abs(float(old[*k, "all"]["diff"]) - r["diff"]) < 1e-9, k
        for t, q in zip(TIERS, r.pop("p_single")):
            o = float(old[*k, t]["p"]); assert abs(o - q) <= 1e-9 * max(o, 1e-250) + 1e-250, (k, t, o, q)
        r["p_mcnemar_holm"] = float(old[*k, "all"]["p_holm"])
    print("check against mcnemar.csv passed:", len(over), "comparisons, products per run:", {r["products"] for r in over})
    lo = lambda r: r["folder"].startswith("lora")
    print("Holm families:", holm(over, "p", lo), holm(over, "p_product", lo), holm(tier, "p", lo), holm(tier, "p_kept", lo))
    for name, rows in (("overall", over), ("tiers", tier), ("ci", ci)):
        with open(ROOT / f"results/grouped_{name}.csv", "w", newline="") as h:
            w = csv.DictWriter(h, rows[0]); w.writeheader(); w.writerows(rows)
