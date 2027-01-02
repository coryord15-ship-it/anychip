#!/usr/bin/env python3
"""Lane AF5: 9070 XT integer DEEP at 4096: _int_mm (int8 inputs, int32 out)
timed 5 reps + exactness vs int64 reference at 1024, and plain int32 GEMM
attempts NN/NT at 4096 (WONT text is the result). Extends lane W. Full-grid."""
import time, torch
t = None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i):
        t = i
dev = f"cuda:{t}"
cells = 0
try:
    n = 4096
    a = torch.randint(-8, 8, (n, n), device=dev, dtype=torch.int8)
    b = torch.randint(-8, 8, (n, n), device=dev, dtype=torch.int8)
    c = torch._int_mm(a, b.t()); torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(5): c = torch._int_mm(a, b.t())
    torch.cuda.synchronize(); secs = (time.perf_counter() - t0) / 5
    print(f"RUNS 9070xt int_mm {n}^3: {2.0*n**3/secs/1e12:.3f} TFLOP/s (int8->int32)", flush=True)
    cells += 1
    del a, b, c; torch.cuda.empty_cache()
except Exception as e:
    print(f"WONT 9070xt int_mm 4096: {type(e).__name__}: {str(e)[:200]}", flush=True)
    try: torch.cuda.empty_cache()
    except Exception: pass
try:
    m = 1024
    a = torch.randint(-8, 8, (m, m), device=dev, dtype=torch.int8)
    b = torch.randint(-8, 8, (m, m), device=dev, dtype=torch.int8)
    c = torch._int_mm(a, b.t())
    ref = a.long().cpu() @ b.long().cpu().t()
    print(f"RUNS 9070xt int_mm grade {m}^3: exact={bool((c.long().cpu() == ref).all())}", flush=True)
    cells += 1
    del a, b, c; torch.cuda.empty_cache()
except Exception as e:
    print(f"WONT 9070xt int_mm grade: {type(e).__name__}: {str(e)[:200]}", flush=True)
for mode in ("NN", "NT"):
    try:
        n = 4096
        a = torch.randint(-8, 8, (n, n), device=dev, dtype=torch.int32)
        b = torch.randint(-8, 8, (n, n), device=dev, dtype=torch.int32)
        c = a @ b if mode == "NN" else a @ b.t()
        torch.cuda.synchronize()
        print(f"RUNS 9070xt int32 {mode} {n}^3 via {c.dtype}", flush=True)
        cells += 1
        del a, b, c; torch.cuda.empty_cache()
    except Exception as e:
        print(f"WONT 9070xt int32 {mode} 4096: {type(e).__name__}: {str(e)[:200]}", flush=True)
        try: torch.cuda.empty_cache()
        except Exception: pass
print(f"CELLS {cells}")
