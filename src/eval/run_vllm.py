"""Evaluate one model or quantized checkpoint in vLLM. Same data, prompts, scoring and output files as run_gguf.py."""
import argparse, json, math, os, platform, re, struct, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/eval"))
import environment  # noqa: E402,F401
from metrics import judge, summarize  # noqa: E402
from run_gguf import DATA, encode, load_items  # noqa: E402

NOT_LM = re.compile(r"visual|vision|audio|mtp|multi_modal")


def sizes(folder, nf4=False):
    """(bytes of all weight files, bytes of the language model only with tied weights once). nf4: estimate for in-flight NF4."""
    folder, total, lm = Path(folder), 0, 0
    cfg = json.loads((folder / "config.json").read_text())
    tied = cfg.get("tie_word_embeddings", cfg.get("text_config", {}).get("tie_word_embeddings", False))
    for f in folder.glob("*.safetensors"):
        total += f.stat().st_size
        with open(f, "rb") as h:
            head = json.loads(h.read(struct.unpack("<Q", h.read(8))[0]))
        for name, t in head.items():
            if name == "__metadata__" or NOT_LM.search(name) or (tied and name.startswith("lm_head")):
                continue
            size = t["data_offsets"][1] - t["data_offsets"][0]
            if nf4 and len(t["shape"]) == 2 and not re.search(r"embed|lm_head|norm", name):
                size = math.prod(t["shape"]) * (0.5 + (1 + 8 / 256) / 64)  # 4 bits + double-quantized scales
            lm += size
    return total, int(lm)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="HF id, for the tokenizer and chat template")
    p.add_argument("--path", help="quantized checkpoint folder (default: the original model)")
    p.add_argument("--bnb", action="store_true", help="load with bitsandbytes (NF4 in flight, or a saved int8 checkpoint)")
    p.add_argument("--run", required=True, help="output folder under results/")
    p.add_argument("--split", choices=DATA, default="test")
    p.add_argument("--prompt", default="few_shot")
    p.add_argument("--max-new", type=int, default=64)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    out = ROOT / "results" / a.run
    if (out / "metrics.json").exists():
        sys.exit(f"{out} already has results; choose another --run")
    out.mkdir(parents=True, exist_ok=True)
    items = load_items(a.split, a.limit)
    ids, sample = encode(items, a.model, a.prompt, "official")
    from huggingface_hub import snapshot_download
    folder = a.path or snapshot_download(a.model, local_files_only=True, allow_patterns=["*.json", "*.safetensors"])
    cfg = json.loads((Path(folder) / "config.json").read_text())
    nf4 = a.bnb and "quantization_config" not in cfg  # NF4 in flight, from the original or a merged LoRA model
    total, lm = sizes(folder, nf4=nf4)
    import vllm
    from vllm import LLM, SamplingParams
    extra = {"quantization": "bitsandbytes", "load_format": "bitsandbytes"} if a.bnb else {}
    llm = LLM(a.path or a.model, **extra, dtype="bfloat16", max_model_len=1024, max_num_seqs=64, gpu_memory_utilization=0.92,
              seed=0, enable_prefix_caching=False,
              limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0} if "vision_config" in cfg else None)
    t0 = time.time()
    # special tokens stay visible, as in llama.cpp, so stray ones count as invalid JSON in both engines
    ans = llm.generate([{"prompt_token_ids": x} for x in ids], SamplingParams(temperature=0, max_tokens=a.max_new, skip_special_tokens=False))
    seconds, rows = time.time() - t0, []
    with open(out / "outputs.jsonl", "w", encoding="utf-8") as f:
        for it, r, x in zip(items, ans, ids, strict=True):
            o = r.outputs[0]
            it.update(response=o.text, tokens_in=len(x), tokens_out=len(o.token_ids), stop="limit" if o.finish_reason == "length" else "eos",
                      flags=judge(o.text, it["truth"], it["command"], it["distractor"]))
            rows.append(it); f.write(json.dumps(it, ensure_ascii=False) + "\n")
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    m = dict(run=a.run, args=vars(a), engine="vllm", engine_version=vllm.__version__, gpu=smi, host=platform.node(), job=os.environ.get("PBS_JOBID"),
             date=datetime.now(timezone.utc).isoformat(timespec="seconds"), file_bytes=total, lm_bytes=lm, lm_bytes_estimated=nf4,
             quantization_config=cfg.get("quantization_config"), prompt_sample=sample, truncated=sum(r["stop"] == "limit" for r in rows),
             seconds=round(seconds, 1), metrics=summarize(rows))
    (out / "metrics.json").write_text(json.dumps(m, indent=1, ensure_ascii=False))
    print(f"RESULT {a.run}: EMR", {t: v["emr"] for t, v in m["metrics"].items()}, f"valid={m['metrics']['all']['schema_valid']} {seconds:.0f}s", flush=True)


if __name__ == "__main__":
    main()
