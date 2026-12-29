"""Rebuild results/<set>/<model>/<run>/outputs.jsonl from the compressed answers and the dataset, and score every answer again.
Stops with an error if any score differs from the stored metrics.json. Needs about 1.7 GB of disk space, no GPU.
Usage: python src/eval/restore_outputs.py [--check-only]"""
import gzip, json, sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/eval"))
from metrics import judge, summarize  # noqa: E402
from run_gguf import load_items  # noqa: E402

WRITE = "--check-only" not in sys.argv


def restore(path):
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for it, line in zip(load_items("test"), f, strict=True):
            a = json.loads(line)
            assert (a.pop("id"), a.pop("tier")) == (it["id"], it["tier"]), path
            it.update(a, flags=judge(a["response"], it["truth"], it["command"], it["distractor"]))
            rows.append(it)
    if WRITE:
        with open(path.with_name("outputs.jsonl"), "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
    stored = json.loads(path.with_name("metrics.json").read_text(encoding="utf-8"))["metrics"]
    return json.loads(json.dumps(summarize(rows))) == stored


if __name__ == "__main__":
    files = sorted((ROOT / "results").glob("*/*/*/outputs.jsonl.gz"))
    with Pool() as p:
        ok = p.map(restore, files, chunksize=4)
    bad = [str(f.parent) for f, o in zip(files, ok) if not o]
    print(f"{len(files)} runs scored again, {len(bad)} differ from the stored metrics", *bad, sep="\n")
    sys.exit(bool(bad) or not files)
