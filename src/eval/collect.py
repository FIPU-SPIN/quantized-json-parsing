"""Table of all finished runs under results/<group>/<model>/<level>__<calib>. Usage: collect.py [group] -> prints, writes results/<group>.csv"""
import csv, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
group = sys.argv[1] if len(sys.argv) > 1 else "base"
LEVELS = "BF16 Q8_0 Q6_K Q5_K_M Q4_K_M IQ4_XS Q3_K_M IQ3_XXS Q2_K IQ2_XXS IQ1_S gptq-w8 bnb-int8 awq-w4 gptq-w4 bnb-nf4".split()
MODELS = ["Qwen3.5-0.8B", "Llama-3.2-3B-Instruct", "Llama-3.1-8B-Instruct", "Qwen3.5-9B", "gemma-4-12B-it"]
rows = []
for f in (ROOT / "results" / group).glob("*/*/metrics.json"):
    m = json.loads(f.read_text()); level, calib = f.parent.name.split("__"); a = m["metrics"]
    rows.append(dict(model=f.parent.parent.name, level=level, calib=calib, gb=round(m.get("lm_bytes", m["file_bytes"]) / 1e9, 2), emr=a["all"]["emr"],
                     ci_low=a["all"]["emr_ci95"][0], ci_high=a["all"]["emr_ci95"][1], **{t: a[t]["emr"] for t in ("tier_0", "tier_1", "tier_2", "tier_3")},
                     valid=a["all"]["schema_valid"], valid_but_wrong=a["all"]["valid_but_wrong"], action=a["all"]["action"], product=a["all"]["product"],
                     quantity=a["all"]["quantity"], t3_distractor=a["tier_3"]["distractor_quantity"], t1_copied=a["tier_1"]["copied_wrong_product"], n=a["all"]["n"]))
rows.sort(key=lambda r: (MODELS.index(r["model"]), LEVELS.index(r["level"]), ["none", "general", "task"].index(r["calib"])))
if rows:
    with open(ROOT / "results" / f"{group}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
print(f"{len(rows)} runs")
for m in MODELS:
    r = [x for x in rows if x["model"] == m]
    if r:
        print(f"\n{m}\n{'level':9}{'GB':>7} |{'none':>7}{'general':>9}{'task':>7} | tiers 0-3 and valid % for the best calibration")
        for l in LEVELS:
            c = {x["calib"]: x for x in r if x["level"] == l}
            if c:
                b = max(c.values(), key=lambda x: x["emr"])
                print(f"{l:9}{b['gb']:7.2f} |" + "".join(f"{(format(c[k]['emr'], '.1f') if k in c else '-'):>{w}}" for k, w in (("none", 7), ("general", 9), ("task", 7)))
                      + f" | {b['tier_0']:.1f} {b['tier_1']:.1f} {b['tier_2']:.1f} {b['tier_3']:.1f}  {b['valid']:.1f} ({b['calib']})")
