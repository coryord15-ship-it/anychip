#!/usr/bin/env python3
"""WHY phase W6 — torch-lane check at the valley coordinates: _scaled_mm
e4m3 vs plain bf16 matmul, median-of-9 timing after warmup."""
import os, sys, glob
for cand in glob.glob(os.path.expanduser('~/torch211-venv/bin/python')) + \
            glob.glob(os.path.expanduser('~/tensile-venv/bin/python')):
    if os.path.exists(cand):
        if os.path.abspath(sys.executable) != os.path.abspath(cand):
            os.execv(cand, [cand, os.path.abspath(__file__)])
import torch, time
assert '9070' in torch.cuda.get_device_name(0), torch.cuda.get_device_name(0)
print('torch', torch.__version__, torch.cuda.get_device_name(0), flush=True)

def bench(fn, reps=9):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    ts.sort()
    return ts[len(ts) // 2]

for (m, n, k) in [(256, 256, 1024), (256, 256, 2048), (512, 512, 4096),
                  (512, 512, 5120), (1024, 1024, 2048), (2048, 2048, 4096)]:
    a8 = torch.randn(m, k, device='cuda').clamp(-8, 8).to(torch.float8_e4m3fn)
    b8 = torch.randn(k, n, device='cuda').clamp(-8, 8).to(torch.float8_e4m3fn).t()
    sa = torch.tensor(1.0, device='cuda')
    sb = torch.tensor(1.0, device='cuda')
    ab = torch.randn(m, k, device='cuda', dtype=torch.bfloat16)
    bb = torch.randn(k, n, device='cuda', dtype=torch.bfloat16)
    t8 = bench(lambda: torch._scaled_mm(a8, b8, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16))
    tb = bench(lambda: ab @ bb)
    print(f"{m}x{n}x{k}: fp8 _scaled_mm {t8:.4f} ms | bf16 {tb:.4f} ms | bf16/fp8 {tb/t8:.2f}x", flush=True)
print('DONE', flush=True)
