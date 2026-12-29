# quantized-json-parsing

Code, data and results for the paper *How Low Can You Go? Quantization Limits of Small LLMs for JSON Extraction*.

We measure how far five small language models can be compressed before they stop turning noisy shopping commands into correct JSON, with and without LoRA fine-tuning.

- **Models:** Qwen3.5 0.8B, Llama 3.2 3B Instruct, Llama 3.1 8B Instruct, Qwen3.5 9B, Gemma 4 12B it
- **Formats in llama.cpp (GGUF):** BF16, Q8_0, Q6_K, Q5_K_M, Q4_K_M, IQ4_XS, Q3_K_M, IQ3_XXS, Q2_K, IQ2_XXS, IQ1_S
- **Formats in vLLM:** BF16, GPTQ 8-bit, bitsandbytes int8, AWQ 4-bit, GPTQ 4-bit, bitsandbytes NF4
- **Test set:** 1,200 commands, each in four noise levels (4,800 inputs per run)

## Folders

| Folder | Content |
|---|---|
| `data/raw/` | training (9,600 commands), validation (1,200) and test (1,200) sets, with checksums |
| `prompts/` | the system prompt |
| `src/setup/` | download the models and the calibration text, convert to GGUF |
| `src/quantize/` | calibration texts, AWQ, GPTQ and int8 quantization |
| `src/train/` | LoRA training and merging |
| `src/eval/` | inference, scoring, speed and energy measurement |
| `src/paper/` | statistical tests, tables and figures |
| `jobs/` | PBS job scripts for the cluster |
| `environments/` | exact package versions |
| `results/` | scores and all model answers |

## Results

| Path in `results/` | Content |
|---|---|
| `base`, `base-vllm` | original models in llama.cpp and vLLM |
| `base-cal2`, `base-vllm-cal2` | the same with a second calibration sample |
| `lora-seed42` to `44`, `lora-vllm-seed42` to `44` | LoRA models, three training seeds |
| `speed` | time, energy and memory of the original models |
| `speed-lora` | the same for one LoRA model (Llama 3.2 3B, seed 42) next to its original model |
| `grouped_calibration.csv` | tests of task text against general text as calibration data |
| `training` | training settings and validation loss |

Each accuracy run has its own folder, `<set>/<model>/<format>__<calibration>/`, with `metrics.json` (settings and scores) and `outputs.jsonl.gz` (every model answer). The calibration is `none`, `general` (WikiText-2) or `task` (training commands). The `.csv` files collect all runs of a set.

LoRA adapters and quantized models are not included because of their size. The scripts below create them.

## Check the results without a GPU

Needs Python 3.12 or newer and about 1.7 GB of disk space.

```bash
pip install -r environments/analysis.txt
python src/eval/restore_outputs.py   # scores all 820 runs again from the saved answers
python src/paper/mcnemar.py          # significance tests
python src/paper/grouped.py
python src/paper/grouped_calibration.py
python src/paper/tables_mdpi.py      # tables of the paper
python src/paper/figures_mdpi.py     # figures of the paper
```

`restore_outputs.py` reports any run whose score differs from the stored one.

## Run the experiments again

The job scripts are written for a PBS cluster with NVIDIA A100 40 GB GPUs. Every job uses one GPU. On another system, change the `module` lines and the paths in `src/eval/environment.py`.

1. Create two Python 3.12 environments: `envs/quant` from `environments/quant.txt` (quantization, training, llama.cpp runs) and `envs/serve` from `environments/serve.txt` (vLLM runs). Both use extra package indexes for the CUDA builds of PyTorch.
2. Build llama.cpp b13638 with `jobs/build_llamacpp.pbs`.
3. Run `src/setup/download.py`, then `src/setup/convert_bf16.sh`. The Llama and Gemma models need an accepted licence on Hugging Face.
4. Submit the jobs, for example for one model:

```bash
M=meta-llama/Llama-3.2-3B-Instruct
qsub -v MODEL=$M,CALIB=none+general+task jobs/grid_gguf.pbs     # also writes the calibration texts used by the next jobs
qsub -v MODEL=$M,CALIB=none jobs/grid_vllm.pbs                  # then CALIB=general and CALIB=task
qsub -v MODEL=$M,SEED=42 jobs/lora.pbs                          # training, then SEED=43 and SEED=44
qsub -v MODEL=$M,CALIB=none+general+task,SEED=42 jobs/grid_gguf.pbs
qsub -v MODEL=$M,CALIB=none,SEED=42 jobs/grid_vllm.pbs
qsub -v MODEL=$M,ENGINE=gguf jobs/speed.pbs                     # then ENGINE=vllm
qsub -v MODEL=$M,SEED=42 jobs/speed_lora.pbs                    # needs the LoRA model and its llama.cpp results
```

Jobs skip runs that already have results. To repeat a run, move its folder in `results/` away first. `SAMPLE=2` uses the second calibration sample.

`src/eval/collect.py <set>`, `src/eval/collect_speed.py speed` (or `speed-lora`) and `src/eval/tradeoff.py` write the `.csv` files.

## Scoring

An answer is correct only if action, product and quantity all match. Letter case and extra spaces are ignored. Text around the JSON, missing keys and extra keys count as wrong. The parsing rules and the prompt come from [noisy-json-parsing](https://github.com/FIPU-SPIN/noisy-json-parsing).

## Licence

The code is under the MIT licence (see `LICENSE`). The models keep the licences of their authors.
