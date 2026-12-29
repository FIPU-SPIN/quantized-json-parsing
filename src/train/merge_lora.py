"""Merge a LoRA adapter into the ORIGINAL checkpoint files: W + scale * B @ A in float32, rounded once to bf16.
Every other tensor and file is copied unchanged, so the result converts and quantizes exactly like the original model.
Usage: merge_lora.py MODEL ADAPTER_DIR OUT_DIR"""
import json, shutil, sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file

model, adapter, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
src = Path(snapshot_download(model, local_files_only=True, allow_patterns=["*.json", "*.safetensors"]))
cfg = json.loads((adapter / "adapter_config.json").read_text())
assert not cfg.get("use_rslora") and not cfg.get("use_dora") and not cfg.get("rank_pattern") and not cfg.get("alpha_pattern")
scale = cfg["lora_alpha"] / cfg["r"]
lora = load_file(adapter / "adapter_model.safetensors")
pairs = {}
for k, v in lora.items():
    name, part = k.removeprefix("base_model.model.").rsplit(".lora_", 1)
    pairs.setdefault(name + ".weight", {})[part[0]] = v
shards = sorted(src.glob("*.safetensors"))
names = {n for f in shards for n in safe_open(f, "pt").keys()}
# Qwen3.5 loads as a text-only model, whose layer names lack the "language_model" level of the files
pairs = {n if n in names else n.replace("model.layers.", "model.language_model.layers.", 1): v for n, v in pairs.items()}
missing = [n for n in pairs if n not in names]
assert not missing, f"{len(missing)} adapter layers not in the checkpoint: {missing[:3]}"
out.mkdir(parents=True)
for f in src.iterdir():
    if f.is_file() and f.suffix != ".safetensors":
        shutil.copyfile(f, out / f.name)  # copyfile: cached files are read-only, the copies must not be
done, biggest = 0, 0.0
for f in shards:
    with safe_open(f, "pt") as h:
        meta, tensors = h.metadata(), {}
        for n in h.keys():
            t = h.get_tensor(n)
            if n in pairs:
                w, d = t.cuda().float(), scale * pairs[n]["B"].cuda().float() @ pairs[n]["A"].cuda().float()
                assert w.shape == d.shape, (n, w.shape, d.shape)
                biggest = max(biggest, (d.norm() / w.norm()).item())
                t = (w + d).to(t.dtype).cpu(); done += 1
            tensors[n] = t
    save_file(tensors, out / f.name, metadata=meta or {"format": "pt"})
assert done == len(pairs)
print(f"RESULT merged {done} layers from {adapter}, largest relative change {biggest:.3f}")
