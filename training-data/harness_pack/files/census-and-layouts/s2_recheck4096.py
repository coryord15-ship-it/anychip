#!/usr/bin/env python3
"""Battery session 2 — the 4096^3 FP16/BF16 census discrepancy recheck.
Session-1 census: FP16 100.84 TF / BF16 100.70 (method: bench() =
3 warmup + median of 7 single event pairs, operands randn->dtype,
fn = a @ b.t() i.e. NT). Settlement: 200-iter loop in one event
pair, NN, FP16 135.41 / BF16 132.46. Arms below separate METHOD
from CLOCK STATE: every arm carries its own sclk window stamp
(card1/hwmon7, PCI-resolved, 10 ms sampling)."""
import json, os, subprocess, sys, time, threading
_VENV = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(_VENV):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)] + sys.argv[1:])
import torch

OUT = os.path.expanduser("~/battery-out")
os.makedirs(OUT, exist_ok=True)
res = {"boundary": {"device": "RX 9070 XT gfx1201 (PCI 0000:03:00.0)",
                    "rocm": "7.2.4", "stack": "torch 2.11.0+rocm7.2",
                    "date": time.strftime("%Y-%m-%d %H:%M %Z")}}
def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def hwmon_for_pci(pci):
    for card in os.listdir('/sys/class/drm'):
        dev = f'/sys/class/drm/{card}/device'
        try:
            rp = os.path.realpath(dev)
        except OSError:
            continue
        if rp.rstrip('/').endswith(pci):
            hw = os.path.join(dev, 'hwmon')
            if os.path.isdir(hw):
                for h in os.listdir(hw):
                    p = os.path.join(hw, h, 'freq1_input')
                    if os.path.exists(p):
                        return p
    return None

SCLK = hwmon_for_pci('0000:03:00.0')
res['sclk_path'] = SCLK
samples = []  # (monotonic_time, mhz)
stop = threading.Event()
def sampler():
    while not stop.is_set():
        try:
            with open(SCLK) as f:
                samples.append((time.monotonic(), int(f.read().strip()) // 10 ** 6))
        except Exception:
            pass
        time.sleep(0.01)
th = threading.Thread(target=sampler, daemon=True); th.start()

def window_stats(t0, t1):
    vals = [v for (t, v) in samples if t0 <= t <= t1 and v > 0]
    if not vals:
        return {'n': 0}
    vals.sort()
    return {'median': vals[len(vals) // 2], 'p10': vals[len(vals) // 10],
            'p90': vals[int(len(vals) * 0.9)], 'n': len(vals)}

def pin(level):
    r = subprocess.run(["sudo", "-n", "rocm-smi", f"--setperflevel={level}"],
                       capture_output=True, text=True, timeout=30)
    return (r.stdout + r.stderr).strip()[:120]

torch.cuda.set_device(0)
res['pin'] = pin('high')
time.sleep(2)
M = 4096
FLOPS = 2.0 * M ** 3

def bench_census(fn, warmup=3, reps=7):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    return times[len(times) // 2]

def bench_loop(fn, iters=200):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / iters

def tf(ms):
    return FLOPS / ms / 1e9

arms = {}
for dt_name, dt in (("FP16", torch.float16), ("BF16", torch.bfloat16)):
    beat(f"{dt_name} arms")
    a = torch.randn(M, M, device="cuda", dtype=torch.float32).to(dt)
    b = torch.randn(M, M, device="cuda", dtype=torch.float32).to(dt)
    D = {}
    t0 = time.monotonic(); ms = bench_census(lambda: a @ b.t()); t1 = time.monotonic()
    D['A_census_NT'] = {'ms': ms, 'tf': tf(ms), 'sclk': window_stats(t0, t1)}
    t0 = time.monotonic(); ms = bench_loop(lambda: a @ b); t1 = time.monotonic()
    D['B_loop_NN'] = {'ms': ms, 'tf': tf(ms), 'sclk': window_stats(t0, t1)}
    t0 = time.monotonic(); ms = bench_loop(lambda: a @ b.t()); t1 = time.monotonic()
    D['B_loop_NT'] = {'ms': ms, 'tf': tf(ms), 'sclk': window_stats(t0, t1)}
    # sustained burn 3 s, then census method immediately
    s_ev = torch.cuda.Event(enable_timing=True); e_ev = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(); t_burn = time.monotonic()
    burn_end = t_burn + 3.0
    while time.monotonic() < burn_end:
        for _ in range(50):
            a @ b
    torch.cuda.synchronize()
    t0 = time.monotonic(); ms = bench_census(lambda: a @ b.t()); t1 = time.monotonic()
    D['C_census_after_burn_NT'] = {'ms': ms, 'tf': tf(ms), 'sclk': window_stats(t0, t1)}
    t0 = time.monotonic(); ms = bench_census(lambda: a @ b.t(), reps=50); t1 = time.monotonic()
    D['D_census_reps50_NT'] = {'ms': ms, 'tf': tf(ms), 'sclk': window_stats(t0, t1)}
    arms[dt_name] = D
    beat(f"{dt_name}: " + ", ".join(f"{k}={v['tf']:.1f}TF@{v['sclk'].get('median')}" for k, v in D.items()))
    del a, b
    torch.cuda.empty_cache()

res['arms'] = arms
res['unpin'] = pin('auto')
stop.set()
with open(os.path.join(OUT, 's2_census_recheck.json'), 'w') as f:
    json.dump(res, f, indent=1)
for dt_name, D in arms.items():
    print(dt_name, {k: round(v['tf'], 2) for k, v in D.items()}, flush=True)
beat("recheck complete")
