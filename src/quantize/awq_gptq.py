"""Quantize a 16-bit model with AWQ or GPTQ (llm-compressor, compressed-tensors output for vLLM).

Calibration: --calib-text is the same text file as for llama-imatrix (170 chunks of 512 tokens, BOS first where the model has one).
"""
import argparse, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/eval"))
import environment  # noqa: E402,F401

SCHEMES = {"awq-w4": "W4A16_ASYM", "gptq-w4": "W4A16", "gptq-w8": "W8A16"}

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--method", choices=SCHEMES, required=True)
p.add_argument("--out", required=True)
p.add_argument("--calib-text", required=True)
p.add_argument("--chunks", type=int, default=170)
a = p.parse_args()

import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from llmcompressor import oneshot  # noqa: E402
from llmcompressor.modifiers.gptq import GPTQModifier  # noqa: E402
from llmcompressor.modifiers.quantization import QuantizationModifier  # noqa: E402
from llmcompressor.modifiers.transform.awq import AWQModifier  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(a.model)
multimodal = hasattr(AutoConfig.from_pretrained(a.model), "vision_config")
cls = AutoModelForImageTextToText if multimodal else AutoModelForCausalLM
model = cls.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cpu")

ids = tok(Path(a.calib_text).read_text(encoding="utf-8"), add_special_tokens=False)["input_ids"]
chunks = [ids[k * 512:(k + 1) * 512] for k in range(a.chunks)]
assert all(len(c) == 512 for c in chunks), "calibration text too short"
if tok.bos_token_id is not None and "Qwen" not in a.model:
    chunks = [[tok.bos_token_id] + c[1:] for c in chunks]
ds = Dataset.from_list([{"input_ids": c, "attention_mask": [1] * 512} for c in chunks])
print(f"calibration: {len(ds)} samples from {a.calib_text}")

ignore = ["lm_head", "re:.*lm_head", "re:.*vision.*", "re:.*visual.*", "re:.*audio.*", "re:.*embed.*", "re:.*mtp.*"]
kw = dict(targets="Linear", scheme=SCHEMES[a.method], ignore=ignore)
recipe = [AWQModifier(), QuantizationModifier(**kw)] if a.method == "awq-w4" else [GPTQModifier(**kw)]
t0 = time.time()
oneshot(model=model, tokenizer=tok, dataset=ds, recipe=recipe, max_seq_length=512, num_calibration_samples=len(ds))
model.save_pretrained(a.out, save_compressed=True)
tok.save_pretrained(a.out)
if multimodal:
    # llm-compressor copies tokenizer files with the cache's permissions; make read-only ones fresh, writable files
    for f in Path(a.out).iterdir():
        if f.is_file() and not f.stat().st_mode & 0o200:
            content = f.read_bytes(); f.unlink(); f.write_bytes(content)
    AutoProcessor.from_pretrained(a.model).save_pretrained(a.out)
size = sum(f.stat().st_size for f in Path(a.out).glob("*.safetensors")) / 1e9
print(f"RESULT {a.model} quantize {a.method}: {size:.2f} GB in {time.time() - t0:.0f}s, "
      f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
