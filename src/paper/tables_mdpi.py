"""Tables of the paper in the MDPI format: paper/mdpi/tables/<name>.tex and <name>.csv (same numbers, unrounded).
Significance and intervals come from src/paper/grouped.py. Usage: python src/paper/grouped.py && python src/paper/tables_mdpi.py"""
import csv
from data import *

TAB = ROOT / "paper/mdpi/tables"; TAB.mkdir(parents=True, exist_ok=True)
SIG = {(r["folder"], r["model"], r["format"]): (float(r["diff"]), float(r["p_holm"])) for r in csv.DictReader(open(ROOT / "results/grouped_overall.csv"))}
HALF = {(r["folder"], r["model"], r["format"]): (float(r["grouped_hi"]) - float(r["grouped_lo"])) / 2 for r in csv.DictReader(open(ROOT / "results/grouped_ci.csv"))}
SPEED = {(r["engine"], r["model"], r["format"]): r for r in load("speed")}
ENG = {"gguf": "llama.cpp", "vllm": "vLLM"}
label = lambda f: NAME.get(f, f).replace("_", r"\_")
folds = lambda e, trained: [f"lora{'' if e == 'gguf' else '-vllm'}-seed{s}" for s in SEEDS] if trained else ["base" if e == "gguf" else "base-vllm"]
HEAD = " & ".join(SHORT[m].rsplit(" ", 1)[0] + r"\newline " + SHORT[m].rsplit(" ", 1)[1] for m in MODELS)


def arrow(e, m, f, trained):
    """Significant difference from BF16; with LoRA in all three seeds and in the same direction."""
    v = [SIG[x, m, f] for x in folds(e, trained)] if f != "BF16" else [(0, 1)]
    if any(p >= 0.05 for _, p in v): return ""
    return r"$\downarrow$" if all(d < 0 for d, _ in v) else r"$\uparrow$" if all(d > 0 for d, _ in v) else ""


def write(name, caption, groups, rows, first="Format", cols="lCCCCC"):
    body = []
    for i, (title, lines) in enumerate(groups):
        body += ([r"\midrule"] if i else []) + [rf"{title} & {HEAD} \\", r"\midrule", *lines]
    (TAB / f"{name}.tex").write_text("\n".join([r"\begin{table}[H]", rf"\caption{{{caption}\label{{tab:{name}}}}}", rf"\begin{{tabularx}}{{\textwidth}}{{{cols}}}", r"\toprule", *body, r"\bottomrule", r"\end{tabularx}", r"\end{table}", ""]))
    with open(TAB / f"{name}.csv", "w", newline="") as h:
        w = csv.DictWriter(h, rows[0]); w.writeheader(); w.writerows(rows)
    print(name, len(rows))


ARROWS = r"$\downarrow$ and $\uparrow$: significantly lower or higher than BF16 of the same model (sign-flip test grouped by command, Holm correction, $p<0.05$; with LoRA, in all three seeds)."
for e, formats, name in (("gguf", GGUF, "accuracy_gguf"), ("vllm", VLLM, "accuracy_vllm")):
    groups, rows = [], []
    for trained in (False, True):
        lines = []
        for f in formats:
            c = []
            for m in MODELS:
                y = lora(e, m, f) if trained else [base(e, m, f)]; a = arrow(e, m, f, trained)
                c.append((rf"{mean(y):.1f}\,$\pm$\,{sd(y):.1f}" if trained else f"{y[0]:.1f}") + (rf"\,{a}" if a else ""))
                rows.append(dict(engine=ENG[e], format=f, model=m, lora=trained, emr=mean(y), sd=sd(y) if trained else "", vs_bf16={r"$\downarrow$": "lower", r"$\uparrow$": "higher", "": ""}[a]))
            lines.append(f"{label(f)} & " + " & ".join(c) + r" \\")
        groups.append(("With LoRA" if trained else "Without LoRA", lines))
    h = max(HALF[x, m, f] for t in (False, True) for x in folds(e, t) for m in MODELS for f in formats)
    write(name, rf"Exact match rate (\%) in {ENG[e]}. Measured on the 4800 test inputs. With LoRA: mean $\pm$ standard deviation over three training seeds. {ARROWS} The 95\% confidence interval of a single run is at most $\pm${h:.1f} points.", groups, rows)

# BF16 accuracy per noise tier: the reference for the tier figure
rows, groups = [], []
TN = ["Tier 0 (clean)", "Tier 1 (lexical)", "Tier 2 (conversational)", "Tier 3 (self-correction)"]
for trained in (False, True):
    lines = []
    for t, n in zip(TIERS, TN):
        v = [mean(lora("gguf", m, "BF16", t)) if trained else base("gguf", m, "BF16", t) for m in MODELS]
        lines.append(f"{n} & " + " & ".join(f"{x:.1f}" for x in v) + r" \\"); rows += [dict(tier=t, model=m, lora=trained, emr=x) for m, x in zip(MODELS, v)]
    groups.append(("With LoRA" if trained else "Without LoRA", lines))
write("tiers_bf16", r"Exact match rate (\%) of the BF16 models by noise tier. Measured in llama.cpp on 1200 commands per tier. With LoRA: mean over three training seeds.", groups, rows)

# The 4-bit formats, each against BF16 of its own engine
FOUR = [("gguf", "Q4_K_M"), ("gguf", "IQ4_XS"), ("vllm", "awq-w4"), ("vllm", "gptq-w4"), ("vllm", "bnb-nf4")]
rows, groups = [], []
for trained in (False, True):
    lines = []
    for e, f in FOUR:
        c = []
        for m in MODELS:
            g = (lambda x: mean(lora(e, m, x))) if trained else (lambda x: base(e, m, x))
            d = g(f) - g("BF16"); a = arrow(e, m, f, trained); s = f"{d:+.1f}"; s = "0.0" if s in ("+0.0", "-0.0") else s.replace("-", "$-$")
            c.append(s + (f" {a}" if a else "")); rows.append(dict(engine=ENG[e], format=f, model=m, lora=trained, change=d))
        lines.append(f"{label(f).replace(' (bnb)', '')} ({ENG[e]}) & " + " & ".join(c) + r" \\")
    groups.append(("With LoRA" if trained else "Without LoRA", lines))
write("fourbit", r"Change in exact match rate for the five 4-bit formats. Values are percentage points relative to BF16 of the same model and engine. With LoRA: mean over three training seeds. Arrows as in Table~\ref{tab:accuracy_gguf}.", groups, rows)

# Time, energy, memory
for e, formats, mem, memtext in (("gguf", ["BF16", "Q8_0", "Q4_K_M", "IQ4_XS", "Q3_K_M", "Q2_K"], "peak_gib", "peak GPU memory"), ("vllm", VLLM, "weights_gib", "GPU memory of the loaded weights")):
    rows, groups = [], []
    for title, k, d in (("Time (ms)", "ms", 0), ("Energy (J)", "j", 1), ("Memory (GiB)", mem, 1)):
        groups.append((title, [f"{label(f)} & " + " & ".join(f"{SPEED[e, m, f][k]:.{d}f}" for m in MODELS) + r" \\" for f in formats]))
        rows += [dict(engine=ENG[e], measure=title, format=f, model=m, value=SPEED[e, m, f][k]) for f in formats for m in MODELS]
    write("cost_" + e, rf"Time, energy and memory per format in {ENG[e]}. Time and GPU energy are per command, for one command at a time with 16 generated tokens on one A100 40 GB GPU. Memory is the {memtext}. All models are without LoRA.", groups, rows)
