"""Task text against general text as calibration data, tested with the four versions of a command kept together (see grouped.py).
Without LoRA: two calibration samples. With LoRA: three training seeds, first sample. Holm correction over all model-format pairs of one sample or seed.
A difference counts only if it is significant in the same direction in both samples or in all three seeds. Writes results/grouped_calibration.csv."""
import csv, json
from collections import Counter
from multiprocessing import Pool
import numpy as np
from data import *
from grouped import signflip_p, holm

FMT = [("", f) for f in GGUF if calib_of(f) == "general"] + [("-vllm", f) for f in VLLM if calib_of(f) == "general"]
RUNS = [(False, 1, "base{}"), (False, 2, "base{}-cal2")] + [(True, s, "lora{}-seed" + str(s)) for s in SEEDS]


def job(a):
    lora_, run, pat, e, m, f = a
    def get(c):
        x = {}
        for l in open(ROOT / f"results/{pat.format(e)}/{m}/{f}__{c}/outputs.jsonl", encoding="utf-8"):
            r = json.loads(l); x[r["id"], r["tier"]] = int(r["flags"]["exact"])
        assert len(x) == 4800, a
        return x
    t, g = get("task"), get("general"); ids = sorted({i for i, _ in t})
    D = np.array([[t[i, k] - g[i, k] for k in TIERS] for i in ids])
    return dict(lora=lora_, run=run, engine="vllm" if e else "gguf", model=m, format=f, emr_general=sum(g.values()) / 48, emr_task=sum(t.values()) / 48,
                diff=100 * D.mean(), p=signflip_p(D.sum(1)), p_ungrouped=signflip_p(D.ravel()))


if __name__ == "__main__":
    with Pool(12) as p: rows = p.map(job, [(l, r, pat, e, m, f) for l, r, pat in RUNS for m in MODELS for e, f in FMT], chunksize=2)
    fam = lambda r: (r["lora"], r["run"])
    print("Holm families", holm(rows, "p", fam)); holm(rows, "p_ungrouped", fam)
    with open(ROOT / "results/grouped_calibration.csv", "w", newline="") as h:
        w = csv.DictWriter(h, rows[0]); w.writeheader(); w.writerows(rows)
    for l in (False, True):
        g = {}
        for r in rows:
            if r["lora"] == l: g.setdefault((r["engine"], r["model"], r["format"]), []).append(r)
        for lim in (0, 1, 5, 10, 20):
            work = {k: v for k, v in g.items() if max(max(r["emr_general"], r["emr_task"]) for r in v) >= lim}
            out = {}
            for col in ("p_ungrouped_holm", "p_holm"):
                c = Counter()
                for k, v in work.items():
                    s = [(r[col] < 0.05) * (1 if r["diff"] > 0 else -1) for r in v]
                    c["task" if all(x == 1 for x in s) else "general" if all(x == -1 for x in s) else "flip" if {1, -1} <= set(s) else "none"] += 1
                out[col] = dict(c)
            print("LoRA" if l else "base", f"EMR>={lim}: {len(work)} pairs", out)
        print("  consistent and significant:", [f"{SHORT[k[1]]} {k[2]} " + "/".join(f"{r['diff']:+.1f}" for r in v) for k, v in g.items() if all(r["p_holm"] < .05 for r in v)])
        print("  changed by grouping:", [f"{SHORT[k[1]]} {k[2]} " + "/".join(f"{r['diff']:+.1f}" for r in v) for k, v in g.items() if all(r["p_ungrouped_holm"] < .05 for r in v) != all(r["p_holm"] < .05 for r in v)])
