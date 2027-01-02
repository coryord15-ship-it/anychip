#!/usr/bin/env python3
"""Lane AG5: GGUF vehicle MASSIVE round 2: q4_1 (affine blk32 4-bit),
q6_k (affine blk256 6-bit), q5_0 (sym blk32 5-bit), q3_k (affine blk256
3-bit) graded vs fp64 and timed at 8192 (first two) / 4096 (last two).
Same vehicle family as AA5/AB1/AD4/AE2. Full-grid run."""
import time, torch
cells = 0
def q_sym(x, blk, bits):
    shp = x.shape; xb = x.reshape(shp[0], shp[1] // blk, blk); hi = 2 ** (bits - 1) - 1
    m = xb.abs().max(dim=2, keepdim=True).values.clamp(min=1e-8); s = m / hi
    return (torch.clamp(torch.round(xb / s), -hi - 1, hi) * s).reshape(shp)
def q_aff(x, blk, bits):
    shp = x.shape; xb = x.reshape(shp[0], shp[1] // blk, blk); hi = 2 ** bits - 1
    mn = xb.min(dim=2, keepdim=True).values; mx = xb.max(dim=2, keepdim=True).values
    s = ((mx - mn) / hi).clamp(min=1e-8)
    return (torch.clamp(torch.round((xb - mn) / s), 0, hi) * s + mn).reshape(shp)
for name, q, n in (("q4_1", lambda x: q_aff(x, 32, 4), 8192), ("q6_k", lambda x: q_aff(x, 256, 6), 8192),
                   ("q5_0", lambda x: q_sym(x, 32, 5), 4096), ("q3_k", lambda x: q_aff(x, 256, 3), 4096)):
    try:
        g = torch.Generator().manual_seed(67)
        a = torch.randn(n, n, generator=g) * 0.5; b = torch.randn(n, n, generator=g) * 0.5
        ref = a.double() @ b.double()
        t0 = time.perf_counter(); c = q(a) @ q(b); secs = time.perf_counter() - t0
        err = ((c.double() - ref).abs() / ref.abs().clamp(min=1e-6)).mean().item()
        print(f"EMU-RUNS gguf {name} massive {n}^3: mean-rel-err={err:.5f} emu-time={secs:.1f}s eff={2.0*n**3/secs/1e12:.4f} TFLOP/s", flush=True); cells += 1
        del a, b, ref, c
    except Exception as e:
        print(f"EMU-WONT gguf {name} massive {n}^3: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
