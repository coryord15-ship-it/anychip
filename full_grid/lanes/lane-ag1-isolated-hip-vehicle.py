#!/usr/bin/env python3
"""Lane AG1: isolated HIP vehicle check on 5700 XT + iGPU: plain fp16 GEMM
timed at 4096 in a subprocess per card (segfault contained). Plain-float
GEMMs are the built/HIP path these cards run; scaled_mm segfaults are on
record in AD1/AE6. Full-grid run."""
import subprocess, sys
cells = 0
CHILD = r"""
import torch, sys, time
name = sys.argv[1]; n = int(sys.argv[2])
t = None
for i in range(torch.cuda.device_count()):
    if name in torch.cuda.get_device_name(i): t = i
dev = f"cuda:{t}"
a = torch.randn(n, n, device=dev, dtype=torch.float16) * 0.5
b = torch.randn(n, n, device=dev, dtype=torch.float16) * 0.5
c = a @ b; torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(3): c = a @ b
torch.cuda.synchronize(); secs = (time.perf_counter() - t0) / 3
print(f"RUNS hip-vehicle fp16 {n}^3: {2.0*n**3/secs/1e12:.3f} TFLOP/s", flush=True)
"""
for card, match in (("5700xt", "5700"), ("igpu", "Ryzen 9")):
    for n in (4096,):
        p = subprocess.run([sys.executable, "-c", CHILD, match, str(n)],
                           capture_output=True, text=True, timeout=900)
        out = (p.stdout or "") + (p.stderr or "")
        ran = out.count("RUNS ")
        cells += ran
        tail = out.strip().splitlines()[-1][:220] if out.strip() else ""
        print(f"ISOLATED {card} hip-vehicle fp16 {n}^3: rc={p.returncode} runs={ran} tail={tail}", flush=True)
print(f"CELLS {cells}")
