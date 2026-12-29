"""bf16 LoRA training: r=32, alpha=64, all attention + MLP projections, 3 epochs, lr 1e-4, effective batch 16.
Prompts are rendered exactly as in evaluation; the loss covers only the JSON answer and the end-of-turn token.
Trains on the TRAINING split (all four tiers), reads the validation split for the loss after each epoch, never the test split.
Usage: train_lora.py --model org/name --seed 42 --out DIR   |   train_lora.py --model org/name --check MERGED_DIR"""
import argparse, csv, json, math, os, platform, random, sys, time
from pathlib import Path

os.environ["USE_HUB_KERNELS"] = "NO"
import torch  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup, set_seed  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/eval"))
from metrics import TIERS  # noqa: E402
from run_gguf import render  # noqa: E402

FILES = {"train": "train_dataset_v3.csv", "val": "val_dataset_v3.csv"}
SKIP = ("vision", "visual", "audio", "lm_head", "embed", "projector", "mtp")


def examples(tok, model, split):
    end = tok.convert_tokens_to_ids("<|eot_id|>" if "Llama" in model else "<turn|>" if "gemma" in model else "<|im_end|>")
    assert isinstance(end, int) and end != tok.unk_token_id
    with open(ROOT / "data/raw" / FILES[split], encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    prompts = [render(tok, model, r[c], "few_shot") for r in rows for c in TIERS.values()]
    answers = [json.dumps({"action": r["ground_truth_action"], "product": r["ground_truth_product"], "quantity": int(r["ground_truth_quantity"])},
                          ensure_ascii=False, separators=(",", ":")) for r in rows for _ in TIERS]
    P, A = (tok(x, add_special_tokens=False)["input_ids"] for x in (prompts, answers))
    return [(p, a + [end]) for p, a in zip(P, A, strict=True)]


def loss_sum(model, batch, pad):
    """Summed cross-entropy over the answer tokens. Right padding; logits only from the first answer token on."""
    longest = max(len(p) + len(a) for p, a in batch)
    ids = torch.tensor([p + a + [pad] * (longest - len(p) - len(a)) for p, a in batch], device=0)
    mask = torch.tensor([[1] * (len(p) + len(a)) + [0] * (longest - len(p) - len(a)) for p, a in batch], device=0)
    lab = torch.tensor([[-100] * len(p) + a + [-100] * (longest - len(p) - len(a)) for p, a in batch], device=0)
    first = min(len(p) for p, _ in batch) - 1
    logits = model(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=torch.arange(first, longest - 1, device=0)).logits
    assert logits.shape[1] == longest - 1 - first, logits.shape
    return torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), lab[:, first + 1:].flatten(), ignore_index=-100, reduction="sum")


@torch.no_grad()
def val_loss(model, data, pad, bs=32):
    model.eval()
    s = sum(loss_sum(model, data[i:i + bs], pad).item() for i in range(0, len(data), bs))
    model.train()
    return s / sum(len(a) for _, a in data)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path)
    p.add_argument("--check", help="only compute the validation loss of this merged folder")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--micro", type=int, default=16)
    p.add_argument("--checkpointing", action="store_true")
    p.add_argument("--max-steps", type=int, help="trial: stop after this many steps")
    p.add_argument("--val-limit", type=int)
    p.add_argument("--log-every", type=int, help="default: 100, or 10 in a trial")
    p.add_argument("--no-guard", action="store_true", help="diagnosis only: keep going after the loss collapses")
    a = p.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    val = examples(tok, a.model, "val")[:a.val_limit]
    if a.check:
        m = AutoModelForCausalLM.from_pretrained(a.check, dtype=torch.bfloat16, device_map={"": 0})
        return print(f"RESULT merged val_loss={val_loss(m, val, pad):.5f} ({a.check})")
    if (a.out / "train.json").exists():
        sys.exit(f"{a.out} is already trained; choose another --out")
    a.out.mkdir(parents=True, exist_ok=True)
    train = examples(tok, a.model, "train")
    print(f"train={len(train)} val={len(val)} longest={max(len(p) + len(x) for p, x in train)}")
    print("SAMPLE:", repr(tok.decode(train[1][0])[-150:]), "->", repr(tok.decode(train[1][1])))

    set_seed(a.seed)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0})
    targets = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and not any(s in n for s in SKIP)]
    model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, target_modules=targets, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    if a.checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [q for q in model.parameters() if q.requires_grad]
    assert all(q.dtype == torch.float32 for q in params), "adapter weights should be float32"
    per_epoch = math.ceil(len(train) / a.batch)
    total = per_epoch * a.epochs
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = get_linear_schedule_with_warmup(opt, math.ceil(0.03 * total), total)
    log = [dict(epoch=0, val_loss=val_loss(model, val, pad))]
    print(f"before training: val_loss={log[0]['val_loss']:.5f}", flush=True)
    rng, step, t0, stop = random.Random(a.seed), 0, time.time(), False
    every, top = a.log_every or (10 if a.max_steps else 100), 0.0
    torch.cuda.reset_peak_memory_stats()
    model.train()
    for epoch in range(1, a.epochs + 1):
        order = list(range(len(train))); rng.shuffle(order)
        run, seen = 0.0, 0
        for i in range(0, len(order), a.batch):
            batch = [train[j] for j in order[i:i + a.batch]]
            n = sum(len(x) for _, x in batch)
            for k in range(0, len(batch), a.micro):
                loss = loss_sum(model, batch[k:k + a.micro], pad) / n
                loss.backward(); run += loss.item()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if not torch.isfinite(norm):
                sys.exit(f"gradient is not finite at step {step}")
            opt.step(); sched.step(); opt.zero_grad(); step += 1; seen += 1; top = max(top, norm.item())
            if step % every == 0:
                dt = (time.time() - t0) / step
                print(f"step {step}/{total} loss={run / seen:.4f} {dt:.2f}s/step, full run {dt * total / 3600:.1f} h, "
                      f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB, lr={sched.get_last_lr()[0]:.2e} max_gradnorm={top:.2f}", flush=True)
                if not a.no_guard and step >= 200 and run / seen > 5 * log[0]["val_loss"]:
                    sys.exit(f"FAIL training collapsed: loss {run / seen:.3f} at step {step}, validation loss before training was {log[0]['val_loss']:.3f}")
                run, seen, top = 0.0, 0, 0.0
            if stop := (a.max_steps is not None and step >= a.max_steps):
                break
        log.append(dict(epoch=epoch, step=step, val_loss=val_loss(model, val, pad)))
        model.save_pretrained(a.out / f"epoch{epoch}")
        print(f"epoch {epoch}: val_loss={log[-1]['val_loss']:.5f} after {(time.time() - t0) / 60:.0f} min", flush=True)
        if stop:
            break
    best = min(log[1:], key=lambda x: x["val_loss"])["epoch"]
    (a.out / "train.json").write_text(json.dumps(dict(
        args={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}, best_epoch=best, log=log, steps=step, targets=len(targets),
        trainable=sum(q.numel() for q in params), seconds=round(time.time() - t0), peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 1),
        host=platform.node(), job=os.environ.get("PBS_JOBID"), torch=torch.__version__), indent=1))
    print(f"RESULT {a.model} seed={a.seed}: best epoch {best}, val_loss", [round(x["val_loss"], 5) for x in log], flush=True)


if __name__ == "__main__":
    main()
