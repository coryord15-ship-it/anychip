#!/usr/bin/env python3
"""Lane AG3: 9070 XT FP8 emulation track DEPTH: quantize fp32->fp8
(e4m3/e5m2) on the GPU, GEMM in fp32 carrier on the 9070, graded vs fp64
at 2048 and timed at 4096/8192. This is the emulation grade for the 9070
beside its native scaled_mm record. Full-grid run."""
import time, torch
t = None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i):
        t = i
dev = f"cuda:{t}"
cells = 0
for dn in ("float8_e4m3fn", "float8_e5m2"):
    dt = getattr(torch, dn)
    try:
        n = 2048; g = torch.Generator(device="cpu").manual_seed(59)
        a = (torch.randn(n, n, generator=g) * 0.1); b = (torch.randn(n, n, generator=g) * 0.1)
        ref = a.double() @ b.double()
        ag = a.to(device=dev); bg = b.to(device=dev)
        c = ag.to(dt).float() @ bg.to(dt).float(); torch.cuda.synchronize()
        err = ((c.double().cpu() - ref).abs() / ref.abs().clamp(min=1e-6)).mean().item()
        print(f"EMU-RUNS 9070xt fp8 {dn} errgrade {n}^3: mean-rel-err={err:.5f}", flush=True); cells += 1
        del a, b, ref, ag, bg, c; torch.cuda.empty_cache()
    except Exception as e:
        print(f"EMU-WONT 9070xt fp8 {dn} errgrade: {type(e).__name__}: {str(e)[:200]}", flush=True)
        try: torch.cuda.empty_cache()
        except Exception: pass
    for n in (4096, 8192):
        try:
            a = (torch.randn(n, n, device=dev) * 0.1).to(dt).float()
            b = (torch.randn(n, n, device=dev) * 0.1).to(dt).float()
            c = a @ b; torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(3): c = a @ b
            torch.cuda.synchronize(); secs = (time.perf_counter() - t0) / 3
            print(f"EMU-RUNS 9070xt fp8 {dn} timing {n}^3: {2.0*n**3/secs/1e12:.3f} TFLOP/s (fp32 carrier)", flush=True); cells += 1
            del a, b, c; torch.cuda.empty_cache()
        except Exception as e:
            print(f"EMU-WONT 9070xt fp8 {dn} timing {n}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            try: torch.cuda.empty_cache()
            except Exception: pass
print(f"CELLS {cells}")
