"""Evaluate one GGUF file with llama-server on the noisy-parsing data. One folder per run in results/."""
import argparse, csv, json, os, platform, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/eval"))
from metrics import TIERS, judge, summarize  # noqa: E402

DATA = {"test": "test_heldout_v2.csv", "val": "val_dataset_v3.csv"}
SCHEMA = {"type": "object",  # identical to the paper's Ollama `format`
          "properties": {"action": {"type": "string", "minLength": 1}, "product": {"type": "string", "minLength": 1},
                         "quantity": {"type": "integer"}},
          "required": ["action", "product", "quantity"], "additionalProperties": False}
H = "<|start_header_id|>{}<|end_header_id|>\n\n"


def load_items(split, limit=None):
    with open(ROOT / "data/raw" / DATA[split], encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))[:limit]
    return [dict(id=r["id"], tier=t, command=r[c],
                 truth=dict(action=r["ground_truth_action"], product=r["ground_truth_product"], quantity=int(r["ground_truth_quantity"])),
                 distractor=int(r["tier_3_wrong_quantity"]) if t == "tier_3" and r.get("tier_3_wrong_quantity") else None)
            for t, c in TIERS.items() for r in rows]


def render(tok, model, command, prompt, template="official"):
    system = (ROOT / f"prompts/{prompt}.txt").read_text(encoding="utf-8")
    if template == "ollama":  # Ollama's own templates for the two Llama models, as used in the noisy paper
        cut = "Cutting Knowledge Date: December 2023\n\n" if "3.2" in model else ""
        return ("<|begin_of_text|>" + H.format("system") + cut + system + "<|eot_id|>" + H.format("user") + command
                + "<|eot_id|>" + H.format("assistant"))
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": command}]
    # Llama 3.2's template inserts today's date by default: pin it so every run sees the same prompt
    kw = {"date_string": "26 Jul 2024"} if "Llama" in model else {"enable_thinking": False}
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)


def encode(items, model, prompt, template):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    texts = [render(tok, model, i["command"], prompt, template) for i in items]
    return tok(texts, add_special_tokens=False)["input_ids"], texts[0]


def post(port, path, body=None, timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode() if body else None,
                                 {"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout) as r:
        return json.load(r)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gguf", required=True)
    p.add_argument("--model", required=True, help="HF id, for the tokenizer and chat template")
    p.add_argument("--run", required=True, help="output folder under results/")
    p.add_argument("--split", choices=DATA, default="test")
    p.add_argument("--prompt", default="few_shot")
    p.add_argument("--template", choices=["official", "ollama"], default="official")
    p.add_argument("--schema", action="store_true")
    p.add_argument("--max-new", type=int, default=64)
    p.add_argument("--parallel", type=int, default=16)
    p.add_argument("--limit", type=int)
    p.add_argument("--port", type=int, default=20000 + os.getpid() % 20000)
    a = p.parse_args()
    out = ROOT / "results" / a.run
    if (out / "metrics.json").exists():
        sys.exit(f"{out} already has results; choose another --run")
    out.mkdir(parents=True, exist_ok=True)
    items = load_items(a.split, a.limit)
    ids, sample = encode(items, a.model, a.prompt, a.template)
    longest = max(map(len, ids))
    ctx = longest + a.max_new + 16
    exe = ROOT / "tools/llama.cpp/build-gcc13/bin/llama-server"
    env = {**os.environ, "LD_LIBRARY_PATH": os.environ.get("LLAMA_LD", os.environ.get("LD_LIBRARY_PATH", ""))}
    cmd = [str(exe), "-m", a.gguf, "-ngl", "99", "-fa", "on", "--parallel", str(a.parallel), "-c", str(ctx * a.parallel), "--port", str(a.port)]
    with open(out / "server.log", "w") as log:
        srv = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    try:
        for _ in range(600):
            try:
                post(a.port, "/health", timeout=5); break
            except OSError:
                if srv.poll() is not None:
                    sys.exit("llama-server died:\n" + (out / "server.log").read_text()[-3000:])
                time.sleep(1)

        def ask(x):
            body = {"prompt": x, "n_predict": a.max_new, "temperature": 0, "cache_prompt": False}
            if a.schema:
                body["json_schema"] = SCHEMA
            return post(a.port, "/completion", body)
        t0 = time.time()
        with ThreadPoolExecutor(a.parallel) as ex:
            ans = list(ex.map(ask, ids))
        seconds = time.time() - t0
    finally:
        srv.terminate(); srv.wait()
    rows = []
    with open(out / "outputs.jsonl", "w", encoding="utf-8") as f:
        for it, r, x in zip(items, ans, ids, strict=True):
            it.update(response=r["content"], tokens_in=len(x), tokens_out=r["tokens_predicted"], stop=r.get("stop_type"),
                      flags=judge(r["content"], it["truth"], it["command"], it["distractor"]))
            rows.append(it); f.write(json.dumps(it, ensure_ascii=False) + "\n")
    git = subprocess.run(["git", "-C", str(ROOT / "tools/llama.cpp"), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    m = dict(run=a.run, args=vars(a), engine="llama.cpp", engine_commit=git, gpu=smi, host=platform.node(), job=os.environ.get("PBS_JOBID"),
             date=datetime.now(timezone.utc).isoformat(timespec="seconds"), file_bytes=os.path.getsize(a.gguf), prompt_sample=sample,
             truncated=sum(r["stop"] == "limit" for r in rows), seconds=round(seconds, 1), metrics=summarize(rows))
    (out / "metrics.json").write_text(json.dumps(m, indent=1, ensure_ascii=False))
    print(f"RESULT {a.run}: EMR", {t: v["emr"] for t, v in m["metrics"].items()}, f"valid={m['metrics']['all']['schema_valid']} {seconds:.0f}s", flush=True)


if __name__ == "__main__":
    main()
