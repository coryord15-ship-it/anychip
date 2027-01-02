#!/usr/bin/env python3
"""Survey B2: (1) proof-tool interfaces in gap-probe; (2) which GEMM shapes +
dtypes torch actually issues for 3B-shaped linear layers (profiler);
(3) does the Dec 11 override change torch's speed at the known-bad NN shape?
(stock vs override env, separate subprocesses, interleaved rounds)."""
import os, subprocess, textwrap
os.nice(10)
HOME = "~"
VENV = f"{HOME}/torch1201-venv/bin/python"
def out(s=""): print(s, flush=True)
def run(cmd, timeout=300, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
BASE = {"TENSILE_AUTO_GSU_ALGO": "1", "HIP_VISIBLE_DEVICES": "0"}

out("== gap-probe contents")
out(run(f"ls -la {HOME}/joe-link/gap-probe/ | head -30"))
for t in ["proof1201", "proof1201b", "proof1201c"]:
    rc, o = run(f"{HOME}/joe-link/gap-probe/{t} 2>&1 | head -6", timeout=60, env=BASE)
    out(f"-- {t} no-args rc={rc}: {o.strip()[:300]}")
    rc, o = run(f"{HOME}/joe-link/gap-probe/{t} 1024 2048 2048 2>&1 | tail -4", timeout=300, env=BASE)
    out(f"-- {t} 1024 2048 2048: {o.strip()[-500:]}")

TORCH_SNIPPET = textwrap.dedent("""
    import torch, sys
    torch.cuda.init(); dev = "cuda"
    print("device:", torch.cuda.get_device_name(0))
    # shapes a Qwen2.5-3B block issues: hidden 2048, inter 11008
    layers = [(2048,2048),(256,2048),(2048,2048),(11008,2048),(2048,11008),(151936,2048)]
    for M in [1, 128]:
        xs = {k: torch.randn(M, k, device=dev, dtype=torch.float16) for k in set(k for _,k in layers)}
        ws = [(torch.randn(n, k, device=dev, dtype=torch.float16), torch.nn.functional.linear) for n,k in layers]
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for (w, fn) in ws:
                _ = fn(xs[w.shape[1]], w)
            torch.cuda.synchronize()
        for e in prof.key_averages():
            if "gemm" in e.key.lower() or "blas" in e.key.lower() or "mm" in e.key.lower():
                print("KERNEL:", e.key, "shapes:", e.input_shapes if hasattr(e,'input_shapes') else '?')
    # timing at the Dec-11 known-bad shape: M=1024, N=K=2048 FP16 linear
    import statistics
    x = torch.randn(1024, 2048, device=dev, dtype=torch.float16)
    lin = torch.nn.Linear(2048, 2048, bias=False, device=dev, dtype=torch.float16)
    for _ in range(10): _ = lin(x)
    torch.cuda.synchronize()
    ts = []
    for _ in range(7):
        s = torch.cuda.Event(enable_timing=True); e2 = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(20): _ = lin(x)
        e2.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e2) / 20)
    med = statistics.median(ts)
    print(f"TORCH_LINEAR 1024x2048x2048 median {med:.4f} ms = {2*1024*2048*2048/med/1e9:.1f} TF")
""")
open("/tmp/b2_torch.py", "w").write(TORCH_SNIPPET)
for label, extra in [("STOCK", {}), ("OVERRIDE", {"HIPBLASLT_TENSILE_LIBPATH": f"{HOME}/hipblaslt-override/library"})]:
    env = dict(BASE); env.update(extra)
    rc, o = run(f"{VENV} /tmp/b2_torch.py 2>&1 | grep -v Warning | tail -22", timeout=600, env=env)
    out(f"===== torch {label} rc={rc}")
    out(o[-2400:])
out("B2 DONE")
