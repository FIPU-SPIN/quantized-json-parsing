#!/bin/bash
# Convert the five downloaded models to 16-bit GGUF files: models/quantized/<Model>/<Model>-BF16.gguf (about 65 GB in total).
# Run in the project directory. Models can be given as arguments.
set -euo pipefail
PY=${PY:-envs/quant/bin/python}
for M in ${@:-Qwen/Qwen3.5-0.8B meta-llama/Llama-3.2-3B-Instruct meta-llama/Llama-3.1-8B-Instruct Qwen/Qwen3.5-9B google/gemma-4-12B-it}; do
  N=${M##*/}; F=models/quantized/$N/$N-BF16.gguf; [ -f "$F" ] && { echo "skip $F"; continue; }
  mkdir -p "models/quantized/$N"
  S=$($PY -c "import sys; from huggingface_hub import snapshot_download as d; print(d(sys.argv[1], local_files_only=True, allow_patterns=['*.json', '*.safetensors']))" "$M")
  case $N in Qwen3.5*) MTP=--no-mtp;; *) MTP=;; esac  # the unused MTP block would only make the file larger
  $PY tools/llama.cpp/convert_hf_to_gguf.py "$S" --outtype bf16 $MTP --outfile "$F.part" && mv "$F.part" "$F"
done
