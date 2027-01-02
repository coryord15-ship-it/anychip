#!/usr/bin/env python3
"""Lane G: GEMM census on the iGPU (name-asserted, never index-assumed).
Full-grid run, Jan 2, 2027. Stock defaults."""
import time
import torch

target = None
for i in range(torch.cuda.device_count()):
    name = torch.cuda.get_device_name(i)
    print(f"device {i}: {name}", flush=True)
    if "Graphics" in name and "RX" not in name:
        target = i
if target is None:
    print("iGPU not found by name - nothing run")
    print("CELLS 0")
    raise SystemExit(0)

dev = f"cuda:{target}"
cells = 0
for dt, dn in ((torch.float16, "fp16"), (torch.bfloat16, "bf16"), (torch.float32, "fp32")):
    for n in (1024, 2048):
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
print(f"CELLS {cells}")
