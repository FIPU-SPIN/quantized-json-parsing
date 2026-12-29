"""Join speed, energy and memory (results/speed.csv) with accuracy; writes results/tradeoff.csv.
Accuracy: general calibration where the format is calibrated (as in the speed files), otherwise none. LoRA = mean of 3 seeds.
Speed was measured on the original models; LoRA models are assumed to run equally fast (same architecture and size)."""
import csv, statistics as st
from pathlib import Path
R = Path(__file__).resolve().parents[2] / "results"
load = lambda n: list(csv.DictReader(open(R / f"{n}.csv")))  # noqa: E731


def emr(name, model, level):
    v = {r["calib"]: float(r["emr"]) for r in load(name) if (r["model"], r["level"]) == (model, level)}
    return v.get("general", v.get("none"))


rows = []
for s in load("speed"):
    if s["format"] == "BF16-again":
        continue
    g = s["engine"] == "gguf"
    base = emr("base" if g else "base-vllm", s["model"], s["format"])
    lora = [emr(f"lora{'' if g else '-vllm'}-seed{k}", s["model"], s["format"]) for k in (42, 43, 44)]
    rows.append(dict(engine=s["engine"], model=s["model"], format=s["format"], emr_base=base, emr_lora=round(st.mean(lora), 2),
                     memory_gib=s["peak_gib"] if g else s["weights_gib"], memory_kind="peak GPU" if g else "loaded weights",
                     **{k: s[k] for k in ("ms", "ms_rel", "j", "j_rel", "batch_cps", "batch_cps_rel", "batch_j", "batch_j_rel")}))
with open(R / "tradeoff.csv", "w", newline="") as h:
    w = csv.DictWriter(h, rows[0]); w.writeheader(); w.writerows(rows)
print(f"{'engine model format':40}{'base':>6}{'LoRA':>6}{'GiB':>6}{'ms':>7}{'x':>6}{'J':>7}{'x':>6}{'b16x':>6}{'b16Jx':>6}")
for r in rows:
    print(f"{r['engine'] + ' ' + r['model'] + ' ' + r['format']:40}{r['emr_base']:6.1f}{r['emr_lora']:6.1f}" + "".join(
        f"{float(r[k]):{w}}" for k, w in (("memory_gib", "6.1f"), ("ms", "7.0f"), ("ms_rel", "6.2f"), ("j", "7.1f"), ("j_rel", "6.2f"), ("batch_cps_rel", "6.2f"), ("batch_j_rel", "6.2f"))))
