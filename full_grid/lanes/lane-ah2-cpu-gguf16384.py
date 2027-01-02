#!/usr/bin/env python3
"""Lane AH2: CPU GGUF emulation top rung: q4_0/q8_0 graded vs fp64 at 16384. Full-grid run."""
import time, torch
cells = 0
def q_sym(x, blk, bits):
    shp = x.shape; xb = x.reshape(shp[0], shp[1] // blk, blk); hi = 2 ** (bits - 1) - 1
    m = xb.abs().max(dim=2, keepdim=True).values.clamp(min=1e-8); s = m / hi
    return (torch.clamp(torch.round(xb / s), -hi - 1, hi) * s).reshape(shp)
for name, q in (("q4_0", lambda x: q_sym(x, 32, 4)), ("q8_0", lambda x: q_sym(x, 32, 8))):
    try:
        n = 16384; g = torch.Generator().manual_seed(73)
        a = torch.randn(n, n, generator=g) * 0.5; b = torch.randn(n, n, generator=g) * 0.5
        ref = a.double() @ b.double()
        t0 = time.perf_counter(); c = q(a) @ q(b); secs = time.perf_counter() - t0
        err = ((c.double() - ref).abs() / ref.abs().clamp(min=1e-6)).mean().item()
        print(f"EMU-RUNS gguf {name} top {n}^3: mean-rel-err={err:.5f} emu-time={secs:.1f}s eff={2.0*n**3/secs/1e12:.4f} TFLOP/s", flush=True); cells += 1
        del a, b, ref, c
    except Exception as e:
        print(f"EMU-WONT gguf {name} top 16384: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
