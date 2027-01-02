import json, os, re, subprocess, sys, threading, time
VENV_PY = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(VENV_PY):
    os.execv(VENV_PY, [VENV_PY, os.path.abspath(__file__)] + sys.argv[1:])
import torch

OUT = os.path.expanduser("~/battery-out")
os.makedirs(OUT, exist_ok=True)
res = {"boundary": {"device": "RX 9070 XT gfx1201", "rocm": "7.2.4",
                    "stack": "torch 2.11.0+rocm7.2",
                    "date": time.strftime("%Y-%m-%d %H:%M %Z"),
                    "note": "rerun of the timing half of s1_cliff_timing after "
                            "the first attempt was killed by the agent stall "
                            "watchdog (silent recursive glob); cliff half "
                            "completed in the first attempt and stands."}}

def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def pin(level):
    try:
        r = subprocess.run(["sudo", "-n", "rocm-smi", f"--setperflevel={level}"],
                           capture_output=True, text=True, timeout=30)
        return (r.stdout + r.stderr).strip()[:120]
    except Exception as e:
        return f"ERR {e}"

torch.cuda.set_device(0)
# the killed job left the card pinned; set auto first, then pin for the runs
res["unpin_leftover"] = pin("auto")
time.sleep(1)
res["pin"] = pin("high")
time.sleep(2)

samples = []
stop_flag = {"stop": False}
def sampler():
    while not stop_flag["stop"]:
        try:
            r = subprocess.run(["rocm-smi", "--showpower", "--showtemp", "--showclocks"],
                               capture_output=True, text=True, timeout=10)
            t = r.stdout
            pw = re.search(r"Average Graphics Package Power \(W\): ([\d.]+)", t)
            tp = re.search(r"Temperature \(Sensor junction\) \(C\): ([\d.]+)", t)
            sc = re.search(r"sclk clock level: \d+: \((\d+)Mhz\)", t)
            mc = re.search(r"mclk clock level: \d+: \((\d+)Mhz\)", t)
            samples.append({"power_w": float(pw.group(1)) if pw else None,
                            "temp_junction_c": float(tp.group(1)) if tp else None,
                            "sclk_mhz": int(sc.group(1)) if sc else None,
                            "mclk_mhz": int(mc.group(1)) if mc else None})
        except Exception:
            pass
        time.sleep(1.0)

def run_arm(name, a, b, gemm, iters=24):
    for _ in range(3):
        gemm(a, b)
    torch.cuda.synchronize()
    samples.clear()
    stop_flag["stop"] = False
    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    ts = []
    for i in range(iters):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(); gemm(a, b); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
        if i % 8 == 7:
            beat(f"  {name}: iter {i + 1}/{iters}")
    stop_flag["stop"] = True
    th.join(timeout=3)
    ts.sort()
    med = ts[len(ts) // 2]
    pw = [x["power_w"] for x in samples if x["power_w"]]
    tp = [x["temp_junction_c"] for x in samples if x["temp_junction_c"]]
    sc = [x["sclk_mhz"] for x in samples if x["sclk_mhz"]]
    return {"arm": name, "median_ms": med,
            "power_w_mean": round(sum(pw) / len(pw), 1) if pw else None,
            "temp_junction_max_c": max(tp) if tp else None,
            "sclk_mhz_min": min(sc) if sc else None,
            "sclk_mhz_max": max(sc) if sc else None,
            "n_power_samples": len(pw)}

M = 8192
flops = 2.0 * M ** 3
arms = []

def fill_randn(dt):
    return torch.randn(M, M, device="cuda", dtype=dt)

def fill_zeros(dt):
    return torch.zeros(M, M, device="cuda", dtype=dt)

def fill_heavy(dt):
    # GPU-side heavy tail: sign-preserving cubic of randn, rescaled.
    # Labelled synthetic; amax/RMS is far above randn's, in the direction
    # of real-weight statistics (W18 species), not a checkpoint tensor.
    z = torch.randn(M, M, device="cuda", dtype=torch.float32)
    x = torch.sign(z) * z.abs() ** 3 * 0.02
    return x.to(dt)

FILLS = {"zeros": fill_zeros, "randn": fill_randn, "heavy_tail_synth": fill_heavy}

for fname, mk in FILLS.items():
    beat(f"bf16_{fname}: building tensors")
    a, b = mk(torch.bfloat16), mk(torch.bfloat16)
    beat(f"bf16_{fname}: running")
    r = run_arm(f"bf16_{fname}", a, b, lambda x, y: x @ y.t())
    r["tflops"] = round(flops / r["median_ms"] / 1e9, 1)
    arms.append(r)
    beat(f"bf16_{fname}: {r['tflops']} TF, {r['power_w_mean']} W, sclk {r['sclk_mhz_min']}-{r['sclk_mhz_max']}, temp max {r['temp_junction_max_c']}")
    del a, b
    torch.cuda.empty_cache()

sa = torch.tensor(1.0, device="cuda"); sb = torch.tensor(1.0, device="cuda")
for fname, mk in FILLS.items():
    beat(f"fp8e4m3_{fname}: building tensors")
    a = mk(torch.float32).to(torch.float8_e4m3fn)
    b = mk(torch.float32).to(torch.float8_e4m3fn)
    beat(f"fp8e4m3_{fname}: running")
    r = run_arm(f"fp8e4m3_{fname}", a, b,
                lambda x, y: torch._scaled_mm(x, y.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32))
    r["tflops"] = round(flops / r["median_ms"] / 1e9, 1)
    arms.append(r)
    beat(f"fp8e4m3_{fname}: {r['tflops']} TF, {r['power_w_mean']} W, sclk {r['sclk_mhz_min']}-{r['sclk_mhz_max']}, temp max {r['temp_junction_max_c']}")
    del a, b
    torch.cuda.empty_cache()

res["data_dependent_timing"] = arms
res["real_tensor_candidates"] = []
for p in (os.path.expanduser("~/models"), "/mnt/win-d/models", "/mnt/win-c/Users/coryo/models"):
    if os.path.isdir(p):
        res["real_tensor_candidates"].append(p + " (dir exists, not swept)")
res["unpin"] = pin("auto")
with open(os.path.join(OUT, "s1_timing.json"), "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps({"arms": arms}, indent=1), flush=True)
beat("timing rerun complete")
