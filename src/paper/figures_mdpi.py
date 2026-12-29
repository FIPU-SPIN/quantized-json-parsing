"""Figures of the paper in the MDPI format: paper/mdpi/figures/<name>.png, 800 DPI, drawn at the text width of the template (5.46 in),
so font sizes here are the printed sizes. Data only from results/*.csv. Usage: python src/paper/figures_mdpi.py [name ...]"""
import csv, statistics as st, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from data import *

FIG = ROOT / "paper/mdpi/figures"
W = 5.46
INK, GRID, AXIS = "#191919", "#e4e4e4", "#8a8a8a"
BASE, LORA = "#f47230", "#257de0"  # without / with LoRA, the same in every figure
HUE = dict(zip(MODELS, ["#E69F00", "#009E73", "#CC79A7", "#0072B2", "#D55E00"]))  # Okabe-Ito, colorblind-safe together with the marker shapes
MEDIAN = "#9a9a9a"
MARK = dict(zip(MODELS, "osD^v"))
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arimo", "Arial", "Nimbus Sans", "DejaVu Sans"], "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9.5,
                     "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 9, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.edgecolor": AXIS, "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "xtick.major.size": 2.5, "ytick.major.size": 0, "lines.linewidth": 1.6, "legend.frameon": False, "savefig.dpi": 800})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png"); plt.close(fig); print("figure", name)


def dots(ax, x, y, color, marker="o", size=22, **k):
    ax.scatter(x, y, s=size, c=color, marker=marker, edgecolors="white", linewidths=0.6, zorder=k.pop("zorder", 4), **k)


def five_panels(h, **k):
    """Five model panels in a 2 x 3 grid; the sixth cell holds the legend."""
    fig, axes = plt.subplots(2, 3, figsize=(W, h), layout="constrained", **k)
    axes[1][2].axis("off")
    return fig, [*axes[0], *axes[1][:2]], axes[1][2]


def accuracy():
    fig, axes, leg = five_panels(4.1)
    for i, (ax, m) in enumerate(zip(axes, MODELS)):
        F = sorted(GGUF, key=lambda f: bpw(m, f)); x = [bpw(m, f) for f in F]; b = [base("gguf", m, f) for f in F]; l = [lora("gguf", m, f) for f in F]
        ax.fill_between(x, [min(v) for v in l], [max(v) for v in l], color=LORA, alpha=0.18, lw=0)
        for y, c, mk in ((b, BASE, "s"), ([mean(v) for v in l], LORA, "o")):
            ax.plot(x, y, color=c); dots(ax, x, y, c, mk, 20)
        ax.set_title(SHORT[m]); ax.set_xscale("log"); ax.set_xlim(1.85, 17.5); ax.set_xticks([2, 3, 4, 6, 8, 16], ["2", "3", "4", "6", "8", "16"]); ax.minorticks_off(); ax.grid(axis="x", visible=False)
        ax.set_ylim(-3, 103); ax.set_yticks(range(0, 101, 20))
        if i not in (0, 3): ax.tick_params(labelleft=False)
    fig.supxlabel("Average bits per weight (log scale)", fontsize=9.5); fig.supylabel("Exact match rate (%)", fontsize=9.5)
    leg.legend(handles=[Line2D([], [], color=BASE, marker="s", ms=5, label="Without LoRA"), Line2D([], [], color=LORA, marker="o", ms=5, label="With LoRA\n(mean)"), Patch(color=LORA, alpha=0.18, label="With LoRA\n(range of 3 seeds)")], loc="center", labelspacing=0.9)
    save(fig, "accuracy_vs_bits")


def tiers():
    """Change from BF16 in points per tier; a frame marks Tier 1 or 3 losing significantly more than Tiers 0 and 2 (grouped_tiers.csv)."""
    F = ["Q4_K_M", "IQ4_XS", "Q3_K_M", "IQ3_XXS", "Q2_K", "IQ2_XXS"]; sig = {}
    for r in csv.DictReader(open(ROOT / "results/grouped_tiers.csv")):
        if r["engine"] == "gguf":
            sig.setdefault((r["folder"].startswith("lora"), r["model"], r["format"], r["tier"]), []).append(float(r["p_holm"]) < 0.05 and float(r["extra"]) > 0)
    cmap = LinearSegmentedColormap.from_list("loss", ["#ffffff", "#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
    fig, axes = plt.subplots(2, 5, figsize=(W, 4.0), sharex=True, sharey=True, layout="constrained")
    for row, trained in enumerate((False, True)):
        get = (lambda m, f, t: mean(lora("gguf", m, f, t))) if trained else (lambda m, f, t: base("gguf", m, f, t))
        for ax, m in zip(axes[row], MODELS):
            v = [[get(m, f, t) - get(m, "BF16", t) for t in TIERS] for f in F]
            ax.imshow([[-x for x in r] for r in v], cmap=cmap, vmin=0, vmax=100, aspect="auto")
            for i, r in enumerate(v):
                for j, x in enumerate(r):
                    s = f"{x:+.0f}"; s = "0" if s in ("+0", "-0") else s.replace("-", "\u2212")
                    ax.text(j, i, s, ha="center", va="center", fontsize=7.6, color="white" if x < -62 else INK)
                    if j in (1, 3) and all(sig[trained, m, F[i], TIERS[j]]):
                        ax.add_patch(Rectangle((j - 0.47, i - 0.46), 0.94, 0.92, fill=False, ec=INK, lw=1.5, zorder=5))
            ax.set_xticks(range(4), ["0", "1", "2", "3"]); ax.set_yticks(range(len(F)), F); ax.grid(False); ax.tick_params(length=0)
            for sp in ax.spines.values(): sp.set_visible(True)
            if row == 0: ax.set_title("\n".join(SHORT[m].rsplit(" ", 1)))
        axes[row][0].set_ylabel("With LoRA" if trained else "Without LoRA")
    fig.supxlabel("Noise tier", fontsize=9.5)
    save(fig, "tiers")


def filesize():
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.2), sharey=True, layout="constrained")
    for ax, (title, get) in zip(axes, (("Without LoRA", lambda m, f: base("gguf", m, f)), ("With LoRA (mean of 3 seeds)", lambda m, f: mean(lora("gguf", m, f))))):
        for m in MODELS:
            F = sorted(GGUF, key=lambda f: base("gguf", m, f, "gb")); x = [base("gguf", m, f, "gb") for f in F]; y = [get(m, f) for f in F]
            ax.plot(x, y, color=HUE[m], zorder=3); dots(ax, x, y, HUE[m], MARK[m], 30)
        ax.set_xscale("log"); ax.set_xlim(0.34, 28); ax.set_xticks([0.5, 1, 2, 4, 8, 16], ["0.5", "1", "2", "4", "8", "16"]); ax.minorticks_off(); ax.grid(axis="x", visible=False)
        ax.set_ylim(55, 100); ax.set_title(title); ax.set_xlabel("File size (GB, log scale)")
    axes[0].set_ylabel("Exact match rate (%)")
    h = [Line2D([], [], color=HUE[m], marker=MARK[m], ms=5.5, label=SHORT[m]) for m in MODELS]
    fig.legend(handles=[h[0], h[3], h[1], h[4], h[2]], loc="outside upper center", ncols=3)
    save(fig, "accuracy_vs_filesize")


def speed():
    S = {(r["engine"], r["model"], r["format"]): r for r in load("speed")}
    rows = [("gguf", f) for f in GGUF[1:]] + [None] + [("vllm", f) for f in VLLM[1:] if f != "bnb-int8"]
    fig, axes = plt.subplots(1, 2, figsize=(W, 4.3), sharey=True, layout="constrained")
    for ax, title, get in zip(axes, ("One command at a time", "16 commands at once"), (lambda r: r["ms_rel"], lambda r: 1 / r["batch_cps_rel"])):
        ax.axvline(1, color=INK, lw=1, ls=(0, (4, 3)), zorder=2)
        for i, k in enumerate(rows):
            if not k: continue
            v = {m: get(S[k[0], m, k[1]]) for m in MODELS}
            ax.plot([st.median(v.values())] * 2, [i - 0.36, i + 0.36], color=MEDIAN, lw=3, zorder=3)
            for m in MODELS: dots(ax, [v[m]], [i], HUE[m], MARK[m], 28)
        ax.axhline(rows.index(None), color=AXIS, lw=0.7); ax.set_title(title); ax.grid(axis="y", visible=False); ax.set_xlim(0.4, 1.8); ax.set_xticks([0.5, 1.0, 1.5])
    axes[0].set_yticks([i for i, k in enumerate(rows) if k], [NAME.get(k[1], k[1]).replace(" (bnb)", "") for k in rows if k]); axes[0].set_ylim(len(rows) - 0.4, -0.6)
    for y, t in ((-0.0, "llama.cpp"), (rows.index(None) + 1, "vLLM")): axes[1].text(1.78, y, t, ha="right", va="center", fontsize=9)
    fig.supxlabel("Time per command relative to BF16 of the same engine", fontsize=9.5); fig.supylabel("Format", fontsize=9.5)
    h = [Line2D([], [], color=HUE[m], marker=MARK[m], ms=5.5, ls="", label=SHORT[m]) for m in MODELS] + [Line2D([], [], color=MEDIAN, lw=3, label="Median")]
    fig.legend(handles=[h[0], h[3], h[1], h[4], h[2], h[5]], loc="outside upper center", ncols=3)
    save(fig, "speed_by_format")


def silent():
    F = ["BF16", "Q4_K_M", "Q2_K", "IQ2_XXS", "IQ1_S"]; C = (("Correct", "#cce3fd", INK), ("Valid JSON, wrong values", "#c4332f", "white"), ("No valid JSON", "#666666", "white"))
    fig, axes = plt.subplots(5, 2, figsize=(W, 6.4), sharex=True, sharey=True, layout="constrained")
    for col, trained in enumerate((False, True)):
        get = (lambda m, f, c: mean(lora("gguf", m, f, c))) if trained else (lambda m, f, c: base("gguf", m, f, c))
        for ax, m in zip(axes[:, col], MODELS):
            for i, f in enumerate(F):
                ok, bad = get(m, f, "emr"), get(m, f, "valid_but_wrong"); left = 0
                for v, (_, c, ink) in zip((ok, bad, 100 - ok - bad), C):
                    ax.barh(i, v, 0.84, left=left, color=c, edgecolor="white", linewidth=0.6)
                    if v >= 3.95: ax.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=8.2, color=ink)
                    left += v
            ax.set_yticks(range(len(F)), F); ax.set_ylim(len(F) - 0.5, -0.5); ax.set_xlim(0, 100); ax.grid(False); ax.set_xticks(range(0, 101, 25))
            if col == 0: ax.set_ylabel("\n".join(SHORT[m].rsplit(" ", 1)))
        axes[0][col].set_title("With LoRA (mean of 3 seeds)" if trained else "Without LoRA")
    fig.supxlabel("Share of test inputs (%)", fontsize=9.5)
    fig.legend(handles=[Patch(color=c, label=n) for n, c, _ in C], loc="outside upper center", ncols=3)
    save(fig, "silent_errors")


def calibration():
    LOW = ["IQ4_XS", "Q3_K_M", "IQ3_XXS", "Q2_K", "IQ2_XXS"]; c2 = runs("base-cal2")
    fig, axes, leg = five_panels(4.1)
    for n, (ax, m) in enumerate(zip(axes, MODELS)):
        ax.axvline(0, color=INK, lw=0.9, zorder=2)
        for i, f in enumerate(LOW):
            b = [base("gguf", m, f, calib="task") - base("gguf", m, f), c2[m, f, "task"]["emr"] - c2[m, f, "general"]["emr"]]
            l = [p - q for p, q in zip(lora("gguf", m, f, calib="task"), lora("gguf", m, f))]
            assert -40 < min(b + l) and max(b + l) < 60, (m, f, b, l)
            for y, v, c, mk in ((i - 0.18, b, BASE, "s"), (i + 0.18, l, LORA, "o")):
                ax.plot([min(v), max(v)], [y, y], color=c, lw=1.3, zorder=3); dots(ax, v, [y] * len(v), c, mk, 22)
        ax.set_title(SHORT[m]); ax.set_yticks(range(len(LOW)), LOW); ax.set_ylim(len(LOW) - 0.5, -0.5); ax.set_xlim(-40, 60); ax.set_xticks([-30, 0, 30, 60], ["\u221230", "0", "+30", "+60"]); ax.grid(axis="y", visible=False)
        if n not in (0, 3): ax.tick_params(labelleft=False)
    fig.supxlabel("Exact match rate, task text minus general text (points)", fontsize=9.5); fig.supylabel("Format", fontsize=9.5)
    leg.legend(handles=[Line2D([], [], color=BASE, marker="s", ms=5, label="Without LoRA\n(2 calibration\nsamples)"), Line2D([], [], color=LORA, marker="o", ms=5, label="With LoRA\n(3 seeds)")], loc="center", labelspacing=0.9)
    save(fig, "calibration")


ALL = dict(accuracy=accuracy, tiers=tiers, filesize=filesize, speed=speed, silent=silent, calibration=calibration)
if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    for n in sys.argv[1:] or ALL: ALL[n]()
