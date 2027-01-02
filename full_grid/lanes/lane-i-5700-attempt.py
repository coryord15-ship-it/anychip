#!/usr/bin/env python3
"""Lane I: RX 5700 XT (gfx1010) torch attempt census.
ATTEMPT EVERYTHING (Cory, Jan 2, 2027): every format gets an attempt on every
processor. Per-cell outcome is RUNS (graded) or WONT (the actual error text is
the recorded result). The 5700's supported lanes run through its HIP rigs and
emulation stack in later batches; this lane records the stock-torch attempt.
Full-grid run, stock ROCm 7.2.4 defaults."""
import time
import torch

target = None
for i in range(torch.cuda.device_count()):
    name = torch.cuda.get_device_name(i)
    print(f"device {i}: {name}", flush=True)
    if "5700" in name:
        target = i
if target is None:
    print("WONT: RX 5700 XT not found by name - nothing run")
    print("CELLS 0")
    raise SystemExit(0)

dev = f"cuda:{target}"
cells = 0
attempts = [(torch.float32, "fp32"), (torch.float16, "fp16"),
            (torch.bfloat16, "bf16"), (torch.int8, "int8")]
for dt, dn in attempts:
    n = 1024
    try:
        a = torch.randint(-8, 8, (n, n), device=dev, dtype=dt) if dt == torch.int8 \
            else torch.randn(n, n, device=dev, dtype=dt)
        b = torch.randint(-8, 8, (n, n), device=dev, dtype=dt) if dt == torch.int8 \
            else torch.randn(n, n, device=dev, dtype=dt)
        c = a @ b
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        reps = 5
        for _ in range(reps):
            c = a @ b
        torch.cuda.synchronize()
        secs = (time.perf_counter() - t0) / reps
        tf = 2.0 * n ** 3 / secs / 1e12
        print(f"RUNS 5700xt {dn} {n}^3: {tf:.3f} TFLOP/s", flush=True)
        cells += 1
    except Exception as e:
        print(f"WONT 5700xt {dn} {n}^3: {type(e).__name__}: {str(e)[:300]}", flush=True)
print(f"CELLS {cells}")
