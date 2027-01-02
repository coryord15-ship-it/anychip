#!/usr/bin/env python3
"""Lane AG4: CPU TF32 emulation track DEPTH: 10-bit-mantissa truncation on
an fp32 carrier, graded vs fp64 at 4096 and timed at 8192. CPU has no
native TF32 GEMM path in torch; emulation is its track (native attempt
recorded first). Full-grid run."""
import time, torch
cells = 0
try:
    a = torch.randn(256, 256); b = torch.randn(256, 256)
    torch.backends.cuda.matmul.allow_tf32 = True
    c = a @ b
    print("RUNS cpu tf32 attempt note: CPU matmul has no TF32 flag effect; emulation track follows", flush=True)
except Exception as e:
    print(f"WONT cpu tf32 native attempt: {type(e).__name__}: {str(e)[:200]}", flush=True)
def trunc10(x):
    xi = x.view(torch.int32)
    shift = 13
    mask = (~((1 << shift) - 1)) & 0xFFFFFFFF
    return (xi & mask).view(torch.float32)
try:
    n = 4096; g = torch.Generator().manual_seed(61)
    a = torch.randn(n, n, generator=g) * 0.5; b = torch.randn(n, n, generator=g) * 0.5
    ref = a.double() @ b.double()
    t0 = time.perf_counter(); c = trunc10(a) @ trunc10(b); secs = time.perf_counter() - t0
    err = ((c.double() - ref).abs() / ref.abs().clamp(min=1e-6)).mean().item()
    print(f"EMU-RUNS cpu tf32-emu errgrade {n}^3: mean-rel-err={err:.5f} emu-time={secs:.1f}s", flush=True); cells += 1
    del a, b, ref, c
except Exception as e:
    print(f"EMU-WONT cpu tf32-emu errgrade: {type(e).__name__}: {str(e)[:200]}", flush=True)
try:
    n = 8192
    a = torch.randn(n, n) * 0.5; b = torch.randn(n, n) * 0.5
    t0 = time.perf_counter(); c = trunc10(a) @ trunc10(b); secs = time.perf_counter() - t0
    print(f"EMU-RUNS cpu tf32-emu timing {n}^3: {2.0*n**3/secs/1e12:.4f} TFLOP/s (fp32 carrier, 1 rep)", flush=True); cells += 1
except Exception as e:
    print(f"EMU-WONT cpu tf32-emu timing 8192: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
