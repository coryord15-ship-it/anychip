#!/usr/bin/env python3
"""Lane AF3: isolated per-cell float-specials attempts on 5700 XT + iGPU
(fp32 NaN-input GEMM at 1024/2048), each in a subprocess so a segfault is
contained and recorded per cell (attempt-everything rule). Full-grid run."""
import subprocess, sys
cells = 0
CHILD = r"""
import torch, sys
name = sys.argv[1]; n = int(sys.argv[2])
t = None
for i in range(torch.cuda.device_count()):
    if name in torch.cuda.get_device_name(i): t = i
dev = f"cuda:{t}"
a = torch.randn(n, n, device=dev) * 0.5; b = torch.randn(n, n, device=dev) * 0.5
a[0, 0] = float("nan")
c = a @ b; torch.cuda.synchronize()
print(f"RUNS specials nan_out={int(torch.isnan(c).sum().item())}", flush=True)
"""
for card, match in (("5700xt", "5700"), ("igpu", "Ryzen 9")):
    for n in (1024, 2048):
        p = subprocess.run([sys.executable, "-c", CHILD, match, str(n)],
                           capture_output=True, text=True, timeout=600)
        out = (p.stdout or "") + (p.stderr or "")
        ran = out.count("RUNS ")
        cells += ran
        tail = out.strip().splitlines()[-1][:200] if out.strip() else ""
        print(f"ISOLATED {card} specials fp32 {n}^3: rc={p.returncode} runs={ran} tail={tail}", flush=True)
print(f"CELLS {cells}")
