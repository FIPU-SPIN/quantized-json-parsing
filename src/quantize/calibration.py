"""Calibration texts for llama-imatrix, same number of tokens (512-token chunks) for every variant.
general: WikiText-2 raw, train split.  task: TRAINING split of the noisy dataset, all four tiers mixed.
Usage: calibration.py MODEL {general,task} OUT.txt [SAMPLE]   (SAMPLE 2 takes the texts right after those of sample 1, so samples never share a text)"""
import csv, json, random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/eval"))
from metrics import TIERS  # noqa: E402
from run_gguf import render  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

TOKENS = 512 * 180  # llama-imatrix is then limited to the first 170 chunks
model, kind, out = sys.argv[1:4]
sample = int(sys.argv[4]) if len(sys.argv) > 4 else 1
tok = AutoTokenizer.from_pretrained(model)
if kind == "task":
    with open(ROOT / "data/raw/train_dataset_v3.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    random.Random(42).shuffle(rows)
    cols = list(TIERS.values())
    docs = (render(tok, model, r[cols[i % 4]], "few_shot") + json.dumps(
        {"action": r["ground_truth_action"], "product": r["ground_truth_product"], "quantity": int(r["ground_truth_quantity"])},
        separators=(",", ":")) for i, r in enumerate(rows))
else:
    text = (ROOT / "data/calibration/wikitext2_raw_train.txt").read_text(encoding="utf-8")
    paras = [p for p in text.split("\n") if len(p) > 200]
    random.Random(42).shuffle(paras)
    docs = iter(paras)
for _ in range(sample):  # keep only the last block
    parts, n = [], 0
    while n < TOKENS:
        d = next(docs); parts.append(d); n += len(tok(d, add_special_tokens=False)["input_ids"]) + 1
Path(out).write_text("\n".join(parts), encoding="utf-8")
print(f"calibration {kind} sample {sample}: {len(parts)} texts, {n} tokens")
