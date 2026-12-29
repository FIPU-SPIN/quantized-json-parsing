"""Table of the speed runs in results/OUT (written to results/OUT.csv). Ratios use the mean of BF16 and BF16-again of the same job.
vLLM memory: use weights_gib. peak_gib also holds the 4 GiB KV cache and leftovers of torch.compile (Qwen 0.8B BF16: 8.7 GiB first, 6.4 GiB again).
Usage: collect_speed.py OUT"""
import csv, json, statistics as st, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
rows = []
for f in sorted((ROOT / "results" / sys.argv[1]).glob("*/*/*/speed.json")):
    r = json.loads(f.read_text()); engine, model, fmt = f.parts[-4:-1]
    by = {}
    for p in r["passes"]:
        by.setdefault(p["name"], []).append(p)
    avg = lambda n, k: st.mean(p[k] for p in by[n])  # noqa: E731
    spread = lambda n, k: 100 * (max(p[k] for p in by[n]) - min(p[k] for p in by[n])) / avg(n, k)  # noqa: E731
    rows.append(dict(engine=engine, model=model, format=fmt, gpu=r["gpu"], file_gb=r.get("file_bytes", 0) / 1e9 or None,
                     weights_gib=r["weights_gib"], peak_gib=max(p["peak_mem_bytes"] for p in by["single"]) / 2**30,
                     ms=avg("single", "latency_ms_median"), ms_p95=avg("single", "latency_ms_p95"), first_ms=avg("first", "latency_ms_median"),
                     j=avg("single", "joules_per_command"), watts=avg("single", "watts"), watts_sampled=avg("single", "watts_sampled"),
                     idle_w=avg("idle", "watts"), natural_ms=avg("natural", "latency_ms_median"), natural_tokens=by["natural"][0]["tokens_out"] / by["natural"][0]["requests"],
                     natural_j=avg("natural", "joules_per_command"), batch_cps=avg("batch16", "commands_per_second"), batch_j=avg("batch16", "joules_per_command"),
                     batch_seconds=avg("batch16", "seconds"), ms_spread=spread("single", "latency_ms_median"), j_spread=spread("single", "joules_per_command"),
                     batch_spread=spread("batch16", "commands_per_second"), batch_j_spread=spread("batch16", "joules_per_command"), seconds=r["total_seconds"]))
for r in rows:
    ref = [x for x in rows if (x["engine"], x["model"]) == (r["engine"], r["model"]) and x["format"].startswith("BF16")]
    for k in ("ms", "j", "batch_cps", "batch_j"):
        r[k + "_rel"] = r[k] / st.mean(x[k] for x in ref) if ref else None
if not rows:
    sys.exit("no speed.json found")
with open(ROOT / "results" / f"{sys.argv[1]}.csv", "w", newline="") as h:
    c = csv.DictWriter(h, rows[0]); c.writeheader(); c.writerows(rows)
print(f"{'engine model format':42}{'peakGiB':>8}{'weights':>8}{'ms':>8}{'x':>6}{'first':>7}{'J':>7}{'x':>6}{'W':>5}{'idleW':>6}{'natTok':>7} |{'cmd/s':>7}{'x':>6}{'J':>7}{'x':>6} | spread% ms/J/cps/J")
for r in rows:
    print(f"{r['engine'] + ' ' + r['model'] + ' ' + r['format']:42}{r['peak_gib']:8.1f}{r['weights_gib'] or 0:8.2f}{r['ms']:8.1f}{r['ms_rel'] or 0:6.2f}{r['first_ms']:7.1f}{r['j']:7.2f}{r['j_rel'] or 0:6.2f}"
          f"{r['watts']:5.0f}{r['idle_w']:6.0f}{r['natural_tokens']:7.1f} |{r['batch_cps']:7.1f}{r['batch_cps_rel'] or 0:6.2f}{r['batch_j']:7.2f}{r['batch_j_rel'] or 0:6.2f} | "
          f"{r['ms_spread']:.1f}/{r['j_spread']:.1f}/{r['batch_spread']:.1f}/{r['batch_j_spread']:.1f}")
