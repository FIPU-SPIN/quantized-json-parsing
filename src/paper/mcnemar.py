"""Exact McNemar tests of every format against BF16 of the same model, engine and training state (same inputs, paired).
Writes results/mcnemar.csv. Holm correction: one family for the overall score, one for the tier scores, separately without and with LoRA."""
import csv, json, sys
from multiprocessing import Pool
from data import *
sys.path.insert(0, str(ROOT / "src/eval"))


def logbinom_p(b, c):  # exact two-sided p, integers only, so no underflow surprises
    from math import comb
    n, k = b + c, min(b, c)
    return min(1.0, float(2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)) if n else 1.0


def job(a):
    folder, engine, model = a
    get = lambda f: {(x["id"], x["tier"]): x["flags"]["exact"] for x in map(json.loads, open(ROOT / f"results/{folder}/{model}/{f}__{calib_of(f)}/outputs.jsonl", encoding="utf-8"))}
    ref, out = get("BF16"), []
    for f in (GGUF if engine == "gguf" else VLLM)[1:]:
        cur = get(f); assert cur.keys() == ref.keys() and len(ref) == 4800, a
        for t in ["all", *TIERS]:
            k = [x for x in ref if t in ("all", x[1])]
            lost, won = sum(ref[x] and not cur[x] for x in k), sum(cur[x] and not ref[x] for x in k)
            out.append(dict(engine=engine, folder=folder, model=model, format=f, tier=t, n=len(k), diff=100 * (won - lost) / len(k), lost=lost, won=won, p=logbinom_p(lost, won)))
    return out


if __name__ == "__main__":
    F = [("base", "gguf"), ("base-vllm", "vllm")] + [(f"lora{v}-seed{s}", e) for s in SEEDS for v, e in (("", "gguf"), ("-vllm", "vllm"))]
    with Pool(12) as p:
        rows = [r for part in p.map(job, [(f, e, m) for f, e in F for m in MODELS], chunksize=1) for r in part]
    fam = {}
    for r in rows:
        fam.setdefault((r["folder"].startswith("lora"), r["tier"] == "all"), []).append(r)
    for g in fam.values():
        worst = 0.0
        for rank, r in enumerate(sorted(g, key=lambda r: r["p"])):
            worst = max(worst, min(1.0, r["p"] * (len(g) - rank))); r["p_holm"] = worst
    with open(ROOT / "results/mcnemar.csv", "w", newline="") as h:
        w = csv.DictWriter(h, rows[0]); w.writeheader(); w.writerows(rows)
    print(len(rows), "tests", {("LoRA" if k[0] else "base") + (" overall" if k[1] else " tiers"): len(g) for k, g in fam.items()})
