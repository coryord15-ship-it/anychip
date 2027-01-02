#!/usr/bin/env python3
"""Lane H: GEMM census on the CPU (9900X3D) - the anchor processor.
Full-grid run, Jan 2, 2027. Stock defaults."""
import time
import torch

print(f"cpu: {torch.__config__.show()[:120]}", flush=True)
print(f"threads: {torch.get_num_threads()}", flush=True)
cells = 0
for dt, dn in ((torch.float32, "fp32"), (torch.float64, "fp64")):
    for n in (1024, 2048):
        a = torch.randn(n, n, dtype=dt)
        b = torch.randn(n, n, dtype=dt)
        for _ in range(2):
            c = a @ b
        t0 = time.perf_counter()
        reps = 5
        for _ in range(reps):
            c = a @ b
        secs = (time.perf_counter() - t0) / reps
        tf = 2.0 * n ** 3 / secs / 1e12
        print(f"cpu {dn} {n}^3: {tf:.3f} TFLOP/s", flush=True)
        cells += 1
print(f"CELLS {cells}")
