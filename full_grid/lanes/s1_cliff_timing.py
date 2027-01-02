import glob, json, os, re, subprocess, sys, threading, time
VENV_PY = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(VENV_PY):
    os.execv(VENV_PY, [VENV_PY, os.path.abspath(__file__)] + sys.argv[1:])
import torch

OUT = os.path.expanduser("~/battery-out")
os.makedirs(OUT, exist_ok=True)
res = {"boundary": {"device": "RX 9070 XT gfx1201", "rocm": "7.2.4",
                    "stack": "torch 2.11.0+rocm7.2",
                    "date": time.strftime("%Y-%m-%d %H:%M %Z")}}

def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def pin(level):
    try:
        r = subprocess.run(["sudo", "-n", "rocm-smi", f"--setperflevel={level}"],
                           capture_output=True, text=True, timeout=30)
        return (r.stdout + r.stderr).strip()[:120]
    except Exception as e:
        return f"ERR {e}"

def bench(fn, warmup=2, reps=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    ts.sort()
    return ts[len(ts) // 2]

torch.cuda.set_device(0)
res["pin"] = pin("high")
time.sleep(2)

# ---------------- Infinity Cache cliff sweep (D2D copy) ---------------------
beat("cliff sweep start")
sizes_mb = [1, 2, 4, 8, 16, 24, 32, 40, 48, 52, 56, 60, 62, 64, 66, 68, 72,
            80, 96, 128, 192, 256, 384, 512]
cliff = []
for mb in sizes_mb:
    n = mb * 1024 * 1024
    src = torch.empty(n, device="cuda", dtype=torch.uint8)
    dst = torch.empty(n, device="cuda", dtype=torch.uint8)
    reps = 9 if mb <= 32 else 5
    ms = bench(lambda: dst.copy_(src), warmup=2, reps=reps)
    gbps = 2 * n / ms / 1e6
    cliff.append({"size_mb": mb, "ms": ms, "gbps": round(gbps, 1)})
    del src, dst
    torch.cuda.empty_cache()
    beat(f"  {mb} MB: {gbps:.0f} GB/s")
res["cliff_d2d_copy"] = cliff

# ---------------- data-dependent timing -------------------------------------
beat("data-dependent timing: looking for real checkpoint tensors")
cands = []
for pat in (os.path.expanduser("~/models/**/*.safetensors"),
            "/mnt/*/models/**/*.safetensors", "/mnt/*/llm/**/*.safetensors",
            os.path.expanduser("~/**/*.safetensors")):
    cands.extend(glob.glob(pat, recursive=True)[:3])
res["real_tensor_candidates"] = cands[:5]

samples = []
stop_flag = {"stop": False}
def sampler():
    while not stop_flag["stop"]:
        try:
            r = subprocess.run(["rocm-smi", "--showpower", "--showtemp",
                                "--showclocks"], capture_output=True, text=True, timeout=10)
            t = r.stdout
            pw = re.search(r"Average Graphics Package Power \(W\): ([\d.]+)", t)
            tp = re.search(r"Temperature \(Sensor junction\) \(C\): ([\d.]+)", t)
            sc = re.search(r"sclk clock level: \d+: \((\d+)Mhz\)", t)
            mc = re.search(r"mclk clock level: \d+: \((\d+)Mhz\)", t)
            samples.append({"t": time.time(),
                            "power_w": float(pw.group(1)) if pw else None,
                            "temp_junction_c": float(tp.group(1)) if tp else None,
                            "sclk_mhz": int(sc.group(1)) if sc else None,
                            "mclk_mhz": int(mc.group(1)) if mc else None})
        except Exception:
            pass
        time.sleep(1.0)

def run_arm(name, make_tensors, gemm, iters=24):
    a, b = make_tensors()
    for _ in range(3):
        gemm(a, b)
    torch.cuda.synchronize()
    samples.clear()
    stop_flag["stop"] = False
    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    ts = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(); gemm(a, b); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    stop_flag["stop"] = True
    th.join(timeout=3)
    ts.sort()
    med = ts[len(ts) // 2]
    pw = [x["power_w"] for x in samples if x["power_w"]]
    tp = [x["temp_junction_c"] for x in samples if x["temp_junction_c"]]
    sc = [x["sclk_mhz"] for x in samples if x["sclk_mhz"]]
    del a, b
    torch.cuda.empty_cache()
    return {"arm": name, "median_ms": med,
            "power_w_mean": round(sum(pw) / len(pw), 1) if pw else None,
            "temp_junction_max_c": max(tp) if tp else None,
            "sclk_mhz_min": min(sc) if sc else None,
            "sclk_mhz_max": max(sc) if sc else None,
            "n_power_samples": len(pw)}

M = 8192
flops = 2.0 * M ** 3
arms = []
fills = {
    "zeros": lambda dt: torch.zeros(M, M, device="cuda", dtype=dt),
    "randn": lambda dt: torch.randn(M, M, device="cuda", dtype=dt),
    # heavy-tail synthetic (labelled): student-t scaled, amax/RMS ~ 20x,
    # standing in for real-weight statistics (W18 cache_s species)
    "heavy_tail_synth": lambda dt: (torch.distributions.StudentT(3.0).sample((M, M)).cuda().to(dt) * 0.05),
}
beat("BF16 arms")
for fname, mk in fills.items():
    r = run_arm(f"bf16_{fname}",
                lambda mk=mk: (mk(torch.bfloat16), mk(torch.bfloat16)),
                lambda a, b: a @ b.t())
    r["tflops"] = round(flops / r["median_ms"] / 1e9, 1)
    arms.append(r)
    beat(f"  bf16_{fname}: {r['tflops']} TF, {r['power_w_mean']} W, sclk {r['sclk_mhz_min']}-{r['sclk_mhz_max']}")
beat("FP8 arms")
for fname, mk in fills.items():
    def mk8(mk=mk):
        a = mk(torch.float32).to(torch.float8_e4m3fn)
        b = mk(torch.float32).to(torch.float8_e4m3fn)
        return a, b
    sa = torch.tensor(1.0, device="cuda"); sb = torch.tensor(1.0, device="cuda")
    r = run_arm(f"fp8e4m3_{fname}", mk8,
                lambda a, b: torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32))
    r["tflops"] = round(flops / r["median_ms"] / 1e9, 1)
    arms.append(r)
    beat(f"  fp8e4m3_{fname}: {r['tflops']} TF, {r['power_w_mean']} W, sclk {r['sclk_mhz_min']}-{r['sclk_mhz_max']}")
res["data_dependent_timing"] = arms
res["unpin"] = pin("auto")

with open(os.path.join(OUT, "s1_cliff_timing.json"), "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps({"cliff": cliff, "arms": arms}, indent=1)[:5000], flush=True)
beat("cliff + timing complete")
