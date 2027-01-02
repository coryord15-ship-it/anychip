#!/usr/bin/env python3
"""Lane AH6: integer massive at 8192: 9070 _int_mm timed + CPU int64/int32 timed. Full-grid run."""
import time, torch
cells = 0
t = None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i):
        t = i
dev = f"cuda:{t}"
try:
    n = 8192
    a = torch.randint(-8, 8, (n, n), device=dev, dtype=torch.int8)
    b = torch.randint(-8, 8, (n, n), device=dev, dtype=torch.int8)
    c = torch._int_mm(a, b.t()); torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(3): c = torch._int_mm(a, b.t())
    torch.cuda.synchronize(); secs = (time.perf_counter() - t0) / 3
    print(f"RUNS 9070xt int_mm {n}^3: {2.0*n**3/secs/1e12:.3f} TFLOP/s (int8->int32)", flush=True); cells += 1
    del a, b, c; torch.cuda.empty_cache()
except Exception as e:
    print(f"WONT 9070xt int_mm 8192: {type(e).__name__}: {str(e)[:200]}", flush=True)
    try: torch.cuda.empty_cache()
    except Exception: pass
for dn, dt in (("int64", torch.int64), ("int32", torch.int32)):
    try:
        n = 8192
        a = torch.randint(-8, 8, (n, n)).to(dt); b = torch.randint(-8, 8, (n, n)).to(dt)
        t0 = time.perf_counter(); c = a @ b; secs = time.perf_counter() - t0
        print(f"RUNS cpu int {dn} {n}^3: time={secs:.1f}s eff={2.0*n**3/secs/1e12:.4f} TFLOP/s (1 rep)", flush=True); cells += 1
        del a, b, c
    except Exception as e:
        print(f"WONT cpu int {dn} 8192: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
