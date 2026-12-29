"""Shared loading for the paper's tables and figures. Everything is read from results/*.csv; nothing is typed in by hand.
Rule for the calibration text: general text (WikiText-2) wherever a format uses calibration, no calibration for BF16, Q8_0, NF4 and int8."""
import csv, statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TAB, FIG = ROOT / "paper/tables", ROOT / "paper/figures"
MODELS = ["Qwen3.5-0.8B", "Llama-3.2-3B-Instruct", "Llama-3.1-8B-Instruct", "Qwen3.5-9B", "gemma-4-12B-it"]
SHORT = dict(zip(MODELS, ["Qwen3.5 0.8B", "Llama 3.2 3B", "Llama 3.1 8B", "Qwen3.5 9B", "Gemma 4 12B"]))
GGUF = ["BF16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "IQ4_XS", "Q3_K_M", "IQ3_XXS", "Q2_K", "IQ2_XXS", "IQ1_S"]
VLLM = ["BF16", "gptq-w8", "bnb-int8", "awq-w4", "gptq-w4", "bnb-nf4"]
NAME = {"gptq-w8": "GPTQ 8-bit", "bnb-int8": "int8 (bnb)", "awq-w4": "AWQ 4-bit", "gptq-w4": "GPTQ 4-bit", "bnb-nf4": "NF4 (bnb)"}
SEEDS = (42, 43, 44)
TIERS = ["tier_0", "tier_1", "tier_2", "tier_3"]


def load(name):
    out = []
    for r in csv.DictReader(open(ROOT / f"results/{name}.csv")):
        out.append({k: (v if k in ("model", "level", "calib", "engine", "format", "host", "gpu", "memory_kind") else float(v) if v else None) for k, v in r.items()})
    return out


_cache = {}
def runs(name):
    if name not in _cache:
        _cache[name] = {(r["model"], r["level"], r["calib"]): r for r in load(name)}
    return _cache[name]


def calib_of(fmt):
    return "none" if fmt in ("BF16", "Q8_0", "bnb-nf4", "bnb-int8") else "general"


def base(engine, model, fmt, col="emr", calib=None):
    return runs("base" if engine == "gguf" else "base-vllm")[model, fmt, calib or calib_of(fmt)][col]


def lora(engine, model, fmt, col="emr", calib=None):
    """The three training seeds as a list."""
    return [runs(f"lora{'' if engine == 'gguf' else '-vllm'}-seed{s}")[model, fmt, calib or calib_of(fmt)][col] for s in SEEDS]


def mean(x): return st.mean(x)
def sd(x): return st.stdev(x)


def bpw(model, fmt):
    """Actual bits per weight of the GGUF file: BF16 stores 16 bits per weight, so size relative to BF16 gives the average."""
    return 16 * base("gguf", model, fmt, "gb") / base("gguf", model, "BF16", "gb")
