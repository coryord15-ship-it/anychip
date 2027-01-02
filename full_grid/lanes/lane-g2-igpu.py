#!/usr/bin/env python3
"""Lane G2: GEMM census on the iGPU - corrected device pick.
Lane G (Jan 2, 2027) found no device matching 'Graphics': on this rig torch
names the iGPU 'AMD Ryzen 9 9900X3D 12-Core Processor'. G2 asserts on that
exact recorded name (never an index assumption). Full-grid run, stock defaults."""
import time
import torch

target = None
for i in range(torch.cuda.device_count()):
    name = torch.cuda.get_device_name(i)
    print(f"device {i}: {name}", flush=True)
    if "9900X3D" in name or "Graphics" in name:
        target = i
if target is None:
    print("WONT: iGPU not found under recorded names - nothing run")
    print("CELLS 0")
    raise SystemExit(0)

dev = f"cuda:{target}"
cells = 0
for dt, dn in ((torch.float16, "fp16"), (torch.bfloat16, "bf16"), (torch.float32, "fp32")):
    for n in (1024, 2048):
        try:
            a = torch.randn(n, n, device=dev, dtype=dt)
            b = torch.randn(n, n, device=dev, dtype=dt)
            for _ in range(3):
                c = a @ b
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            reps = 10
            for _ in range(reps):
                c = a @ b
            torch.cuda.synchronize()
            secs = (time.perf_counter() - t0) / reps
            tf = 2.0 * n ** 3 / secs / 1e12
            ref = a.float() @ b.float()
            err = (c.float() - ref).abs().max().item()
            print(f"igpu {dn} {n}^3: {tf:.2f} TFLOP/s  maxerr {err:.4f}", flush=True)
            cells += 1
        except Exception as e:
            print(f"WONT igpu {dn} {n}^3: {type(e).__name__}: {e}", flush=True)
print(f"CELLS {cells}")
