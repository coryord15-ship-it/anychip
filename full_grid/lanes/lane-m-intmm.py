#!/usr/bin/env python3
"""Lane M: 9070 XT integer GEMM via alternative vehicles.
Lane J recorded WONT for int8/int16/int32/int64 via addmm and a script-side
uint8 randint bug. This lane attempts torch._int_mm (the dedicated int8 GEMM
vehicle) and the fixed uint8 attempt. ATTEMPT EVERYTHING: WONT error text is
the recorded result. Full-grid run, stock defaults."""
import time
import torch

target = None
for i in range(torch.cuda.device_count()):
    name = torch.cuda.get_device_name(i)
    print(f"device {i}: {name}", flush=True)
    if "9070" in name:
        target = i
dev = f"cuda:{target}"
cells = 0
n = 1024

# int8 via torch._int_mm (needs K divisible by 32, int32 accumulate)
try:
    a = torch.randint(-8, 8, (n, n), device=dev, dtype=torch.int8)
    b = torch.randint(-8, 8, (n, n), device=dev, dtype=torch.int8)
    c = torch._int_mm(a, b.t().contiguous().t() if False else b)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(5):
        c = torch._int_mm(a, b)
    torch.cuda.synchronize()
    secs = (time.perf_counter() - t0) / 5
    print(f"RUNS 9070xt int8-_int_mm {n}^3: {2.0 * n**3 / secs / 1e12:.3f} TFLOP/s out={c.dtype}", flush=True)
    cells += 1
except Exception as e:
    print(f"WONT 9070xt int8-_int_mm {n}^3: {type(e).__name__}: {str(e)[:300]}", flush=True)

# uint8 with corrected randint range (lane J bug: negative low for unsigned)
try:
    a = torch.randint(0, 8, (n, n), device=dev, dtype=torch.uint8)
    b = torch.randint(0, 8, (n, n), device=dev, dtype=torch.uint8)
    c = a @ b
    torch.cuda.synchronize()
    print(f"RUNS 9070xt uint8 {n}^3: addmm ran out={c.dtype}", flush=True)
    cells += 1
except Exception as e:
    print(f"WONT 9070xt uint8 {n}^3: {type(e).__name__}: {str(e)[:300]}", flush=True)

print(f"CELLS {cells}")
