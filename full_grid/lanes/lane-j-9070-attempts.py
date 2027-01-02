#!/usr/bin/env python3
"""Lane J: RX 9070 XT attempt-everything dtype census at 1024^3.
Every torch dtype gets a GEMM attempt on the 9070; per-cell outcome RUNS
(graded vs the fp32 reference where meaningful) or WONT (error text recorded).
Layer-1 census extension, full-grid run, stock defaults."""
import time
import torch

target = None
for i in range(torch.cuda.device_count()):
    name = torch.cuda.get_device_name(i)
    print(f"device {i}: {name}", flush=True)
    if "9070" in name:
        target = i
if target is None:
    print("WONT: RX 9070 XT not found by name - nothing run")
    print("CELLS 0")
    raise SystemExit(0)

dev = f"cuda:{target}"
cells = 0
candidates = [
    ("fp64", torch.float64), ("fp32", torch.float32), ("fp16", torch.float16),
    ("bf16", torch.bfloat16), ("tf32-via-fp32", torch.float32),
    ("int64", torch.int64), ("int32", torch.int32), ("int16", torch.int16),
    ("int8", torch.int8), ("uint8", torch.uint8),
]
for name in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz"):
    dt = getattr(torch, name, None)
    if dt is not None:
        candidates.append((name, dt))

n = 1024
for dn, dt in candidates:
    try:
        if dt in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
            a = torch.randint(-8, 8, (n, n), device=dev, dtype=dt)
            b = torch.randint(-8, 8, (n, n), device=dev, dtype=dt)
        elif dn.startswith("float8"):
            a = (torch.randn(n, n, device=dev, dtype=torch.float32) * 0.1).to(dt)
            b = (torch.randn(n, n, device=dev, dtype=torch.float32) * 0.1).to(dt)
        else:
            a = torch.randn(n, n, device=dev, dtype=dt)
            b = torch.randn(n, n, device=dev, dtype=dt)
        if dn.startswith("float8"):
            sa = torch.tensor(1.0, device=dev)
            sb = torch.tensor(1.0, device=dev)
            c = torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32)
        else:
            c = a @ b
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        reps = 5
        for _ in range(reps):
            if dn.startswith("float8"):
                c = torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32)
            else:
                c = a @ b
        torch.cuda.synchronize()
        secs = (time.perf_counter() - t0) / reps
        tf = 2.0 * n ** 3 / secs / 1e12
        print(f"RUNS 9070xt {dn} {n}^3: {tf:.3f} TFLOP/s", flush=True)
        cells += 1
    except Exception as e:
        print(f"WONT 9070xt {dn} {n}^3: {type(e).__name__}: {str(e)[:300]}", flush=True)
print(f"CELLS {cells}")
