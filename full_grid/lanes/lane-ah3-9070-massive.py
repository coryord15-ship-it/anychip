#!/usr/bin/env python3
"""Lane AH3: 9070 XT massive rung: fp16/bf16 timed at 12288 (3 reps) and 16384 (1 rep). Full-grid run."""
import time, torch
t = None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i):
        t = i
dev = f"cuda:{t}"
cells = 0
for dn, dt in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
    for n, reps in ((12288, 3), (16384, 1)):
        try:
            a = torch.randn(n, n, device=dev, dtype=dt) * 0.5
            b = torch.randn(n, n, device=dev, dtype=dt) * 0.5
            c = a @ b; torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(reps): c = a @ b
            torch.cuda.synchronize(); secs = (time.perf_counter() - t0) / reps
            print(f"RUNS 9070xt massive {dn} {n}^3: {2.0*n**3/secs/1e12:.3f} TFLOP/s ({reps} reps)", flush=True); cells += 1
            del a, b, c; torch.cuda.empty_cache()
        except Exception as e:
            print(f"WONT 9070xt massive {dn} {n}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            try: torch.cuda.empty_cache()
            except Exception: pass
print(f"CELLS {cells}")
