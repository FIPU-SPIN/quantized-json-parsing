"""Download the five models (Hugging Face cache) and the general calibration text (WikiText-2 raw, train split).
Some models are gated: accept their licence on Hugging Face and log in with `hf auth login` first."""
import hashlib
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[2]
MODELS = ["Qwen/Qwen3.5-0.8B", "meta-llama/Llama-3.2-3B-Instruct", "meta-llama/Llama-3.1-8B-Instruct", "Qwen/Qwen3.5-9B", "google/gemma-4-12B-it"]
SHA256 = "fc1dd2874bf42e945db9bd38e856ae18010f5c088e7446c706c5ba2f39310ee3"

out = ROOT / "data/calibration/wikitext2_raw_train.txt"
if not out.exists():
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"]), encoding="utf-8", newline="\n")
assert hashlib.sha256(out.read_bytes()).hexdigest() == SHA256, f"{out} differs from the text used in the paper"
print("calibration text OK")
for m in MODELS:
    print(m, "->", snapshot_download(m, allow_patterns=["*.json", "*.jinja", "*.safetensors", "*.model", "*.txt"], ignore_patterns=["original/*"]), flush=True)
