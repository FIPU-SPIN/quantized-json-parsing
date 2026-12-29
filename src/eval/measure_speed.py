"""Speed, memory and energy of one model file, on one GPU. Accuracy is NOT measured here (see run_gguf.py, run_vllm.py).

Passes, always on the same commands and with no prompt cache:
  single   one request at a time, every request writes exactly FIXED tokens (main result; repeated)
  first    one request at a time, 1 token (time until the answer starts)
  natural  one request at a time, the model stops by itself (max 64 tokens)
  batch16  16 requests in parallel, exactly FIXED tokens (repeated)
Energy = difference of the NVML cumulative energy counter over a whole pass. Power is also sampled as a cross-check.
Compare only within one engine and one job (same GPU).
"""
import argparse, json, os, platform, statistics as st, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/eval"))
import pynvml as nv  # noqa: E402
from run_gguf import encode, load_items, post  # noqa: E402

FIXED, NATURAL, PAR = 16, 64, 16  # a correct answer is 16 tokens on average


class Meter:
    """Energy, power, memory and clock of the one GPU this job owns."""

    def __init__(self):
        nv.nvmlInit()
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if vis.startswith("GPU-"):
            self.h = nv.nvmlDeviceGetHandleByUUID(vis.split(",")[0])
        elif nv.nvmlDeviceGetCount() == 1:
            self.h = nv.nvmlDeviceGetHandleByIndex(0)
        else:
            sys.exit(f"cannot tell which GPU is ours: CUDA_VISIBLE_DEVICES={vis!r}, {nv.nvmlDeviceGetCount()} visible")
        self.uuid, self.name = nv.nvmlDeviceGetUUID(self.h), nv.nvmlDeviceGetName(self.h)

    def mem(self):
        return nv.nvmlDeviceGetMemoryInfo(self.h).used

    def measure(self, fn):
        stop, power, mem, clock = threading.Event(), [], [], []

        def sample():
            while not stop.is_set():
                power.append((time.perf_counter(), nv.nvmlDeviceGetPowerUsage(self.h) / 1000))
                mem.append(self.mem()); clock.append(nv.nvmlDeviceGetClockInfo(self.h, nv.NVML_CLOCK_SM))
                stop.wait(0.1)
        th = threading.Thread(target=sample, daemon=True); th.start()
        e0, t0 = nv.nvmlDeviceGetTotalEnergyConsumption(self.h), time.perf_counter()
        res = fn()
        t1, e1 = time.perf_counter(), nv.nvmlDeviceGetTotalEnergyConsumption(self.h)
        stop.set(); th.join()
        sampled = sum((b[0] - a[0]) * (a[1] + b[1]) / 2 for a, b in zip(power, power[1:]))
        return res, dict(seconds=t1 - t0, joules=(e1 - e0) / 1000, watts=(e1 - e0) / 1000 / (t1 - t0),
                         watts_sampled=sampled / max(power[-1][0] - power[0][0], 1e-9), peak_mem_bytes=max(mem),
                         clock_mhz=st.median(clock), temp_c=nv.nvmlDeviceGetTemperature(self.h, nv.NVML_TEMPERATURE_GPU))


class Llama:
    def __init__(self, a, longest, parallel, log):
        self.port, self.par, self.log = 20000 + os.getpid() % 20000 + parallel, parallel, log
        ctx = longest + NATURAL + 16
        env = {**os.environ, "LD_LIBRARY_PATH": os.environ.get("LLAMA_LD", os.environ.get("LD_LIBRARY_PATH", ""))}
        with open(log, "w") as f:  # same options as the accuracy runs
            self.srv = subprocess.Popen([str(ROOT / "tools/llama.cpp/build-gcc13/bin/llama-server"), "-m", a.path, "-ngl", "99", "-fa", "on",
                                         "--parallel", str(parallel), "-c", str(ctx * parallel), "--port", str(self.port)]
                                        + (["--threads", os.environ["LLAMA_THREADS"]] if os.environ.get("LLAMA_THREADS") else []),
                                        stdout=f, stderr=subprocess.STDOUT, env=env)
        for _ in range(600):
            try:
                post(self.port, "/health", timeout=5); return
            except OSError:
                if self.srv.poll() is not None:
                    sys.exit("llama-server died:\n" + Path(log).read_text()[-3000:])
                time.sleep(1)
        sys.exit("llama-server did not start in time")

    def ask(self, x, n, fixed):
        t = time.perf_counter()
        r = post(self.port, "/completion", {"prompt": x, "n_predict": n, "temperature": 0, "cache_prompt": False, "ignore_eos": fixed})
        return time.perf_counter() - t, r["tokens_predicted"]

    def many(self, ids, n, fixed):
        with ThreadPoolExecutor(self.par) as ex:
            return list(ex.map(lambda x: self.ask(x, n, fixed), ids))

    def close(self):
        self.srv.terminate(); self.srv.wait()


class VLLM:
    def __init__(self, a):
        import environment  # noqa: F401
        import vllm
        from huggingface_hub import snapshot_download
        folder = a.path or snapshot_download(a.model, local_files_only=True, allow_patterns=["*.json", "*.safetensors"])
        cfg = json.loads((Path(folder) / "config.json").read_text())
        extra = {"quantization": "bitsandbytes", "load_format": "bitsandbytes"} if a.bnb else {}
        self.version, self.SP = vllm.__version__, vllm.SamplingParams
        # As in the accuracy runs, but with a fixed 4 GiB KV cache (so memory is comparable) and at most 16 requests at once
        self.llm = vllm.LLM(a.path or a.model, **extra, dtype="bfloat16", max_model_len=1024, max_num_seqs=PAR, kv_cache_memory_bytes=4 * 2**30,
                            seed=0, enable_prefix_caching=False,
                            limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0} if "vision_config" in cfg else None)

    def gen(self, ids, n, fixed):
        t = time.perf_counter()
        r = self.llm.generate([{"prompt_token_ids": x} for x in ids],
                              self.SP(temperature=0, max_tokens=n, ignore_eos=fixed, skip_special_tokens=False), use_tqdm=False)
        return time.perf_counter() - t, [len(o.outputs[0].token_ids) for o in r]

    def ask(self, x, n, fixed):
        s, k = self.gen([x], n, fixed)
        return s, k[0]

    def many(self, ids, n, fixed):
        s, k = self.gen(ids, n, fixed)
        return [(None, i) for i in k]

    def close(self):
        pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--engine", choices=["llama.cpp", "vllm"], required=True)
    p.add_argument("--model", required=True, help="HF id, for the tokenizer and chat template")
    p.add_argument("--path", help="GGUF file or checkpoint folder (vLLM default: the original model)")
    p.add_argument("--bnb", action="store_true")
    p.add_argument("--run", required=True, help="output folder under results/")
    p.add_argument("--rows", type=int, default=50, help="test rows for single requests (x 4 tiers)")
    p.add_argument("--batch-rows", type=int, help="test rows for the parallel pass (x 4 tiers)")
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()
    a.batch_rows = a.batch_rows or {"llama.cpp": 120, "vllm": 300}[a.engine]
    out = ROOT / "results" / a.run
    if (out / "speed.json").exists():
        sys.exit(f"{out} already has results; choose another --run")
    out.mkdir(parents=True, exist_ok=True)
    ids, _ = encode(load_items("test", a.rows), a.model, "few_shot", "official")
    many, _ = encode(load_items("test", a.batch_rows), a.model, "few_shot", "official")
    longest, m = max(map(len, ids + many)), Meter()
    before, passes, t_start = m.mem(), [], time.time()

    def record(name, res, d, n_req, fixed):
        toks = [k for _, k in res]
        if fixed and set(toks) != {fixed}:
            sys.exit(f"pass {name}: expected {fixed} tokens per answer, got {sorted(set(toks))}")
        lat = [s * 1000 for s, _ in res if s is not None]
        d.update(name=name, requests=n_req, tokens_out=sum(toks), joules_per_command=d["joules"] / n_req, commands_per_second=n_req / d["seconds"])
        if lat and not name.startswith("batch"):
            q = st.quantiles(lat, n=20)
            d.update(latency_ms_median=st.median(lat), latency_ms_mean=st.mean(lat), latency_ms_p95=q[18])
        passes.append(d)

    def single(eng, name, n, fixed):
        res, d = m.measure(lambda: [eng.ask(x, n, fixed) for x in ids])
        record(name, res, d, len(ids), n if fixed else None)

    def idle():
        time.sleep(5)
        _, d = m.measure(lambda: time.sleep(20))
        passes.append(dict(d, name="idle"))

    eng = Llama(a, longest, 1, out / "server1.log") if a.engine == "llama.cpp" else VLLM(a)
    try:
        for x in ids[:30]:
            eng.ask(x, FIXED, True)  # warm-up, not measured
        for _ in range(a.repeats):
            single(eng, "single", FIXED, True)
        single(eng, "first", 1, True)
        single(eng, "natural", NATURAL, False)
        idle()
        if a.engine == "llama.cpp":
            eng.close(); eng = Llama(a, longest, PAR, out / "server16.log")
        eng.many(many, FIXED, True)  # warm-up: one full pass, because in the trial the first pass was always slower
        for _ in range(a.repeats):
            res, d = m.measure(lambda: eng.many(many, FIXED, True))
            record("batch16", res, d, len(many), FIXED)
    finally:
        eng.close()
    r = dict(run=a.run, args=vars(a), engine=a.engine, engine_version=getattr(eng, "version", None), llama_threads=os.environ.get("LLAMA_THREADS"), gpu=m.name, gpu_uuid=m.uuid, host=platform.node(),
             job=os.environ.get("PBS_JOBID"), date=datetime.now(timezone.utc).isoformat(timespec="seconds"), fixed_tokens=FIXED,
             prompt_tokens_mean=st.mean(map(len, ids)), mem_before_bytes=before, total_seconds=time.time() - t_start, passes=passes)
    if a.engine == "llama.cpp":
        r["file_bytes"] = os.path.getsize(a.path)
    (out / "speed.json").write_text(json.dumps(r, indent=1))
    s, b = [x for x in passes if x["name"] == "single"], [x for x in passes if x["name"] == "batch16"]
    print(f"RESULT {a.run}: single {st.mean(x['latency_ms_median'] for x in s):.1f} ms, {st.mean(x['joules_per_command'] for x in s):.2f} J/command; "
          f"batch16 {st.mean(x['commands_per_second'] for x in b):.1f} commands/s, {st.mean(x['joules_per_command'] for x in b):.2f} J/command; "
          f"{r['total_seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
