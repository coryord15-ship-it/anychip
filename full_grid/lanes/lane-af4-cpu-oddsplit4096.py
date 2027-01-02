#!/usr/bin/env python3
"""Lane AF4: CPU odd-split emulation DEPTH at 4096: mantissa-truncation
emulation for E1M6/E2M5/E3M4/E6M1-style splits (mantissa bits 6/5/4/1 on an
fp32 carrier), graded vs fp64. Faithfulness-first: the truncation model is
the recorded vehicle. Extends lane V (1024) to 4096. Full-grid run."""
import time, torch
cells = 0
def trunc_mantissa(x, mbits):
    xi = x.view(torch.int32)
    shift = 23 - mbits
    mask = (~((1 << shift) - 1)) & 0xFFFFFFFF
    return (xi & mask).view(torch.float32)
for name, mb in (("E1M6-style", 6), ("E2M5-style", 5), ("E3M4-style", 4), ("E6M1-style", 1)):
    try:
        n = 4096
        g = torch.Generator().manual_seed(41)
        a = torch.randn(n, n, generator=g) * 0.5; b = torch.randn(n, n, generator=g) * 0.5
        ref = a.double() @ b.double()
        t0 = time.perf_counter(); c = trunc_mantissa(a, mb) @ trunc_mantissa(b, mb); secs = time.perf_counter() - t0
        err = ((c.double() - ref).abs() / ref.abs().clamp(min=1e-6)).mean().item()
        print(f"EMU-RUNS cpu oddsplit {name} {n}^3: mean-rel-err={err:.5f} emu-time={secs:.1f}s eff={2.0*n**3/secs/1e12:.4f} TFLOP/s", flush=True)
        cells += 1
        del a, b, ref, c
    except Exception as e:
        print(f"EMU-WONT cpu oddsplit {name}: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
