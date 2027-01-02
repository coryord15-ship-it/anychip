#!/usr/bin/env python3
"""Lane AE6: isolated per-cell attempts on 5700 XT + iGPU for TF32-mode fp32
and fp64 at 4096/8192, each attempt in a subprocess so a segfault is
contained and recorded per cell (attempt-everything rule; these sizes and
the tf32 toggle are not yet on record for these cards). Full-grid run."""
import subprocess, sys
cells=0
CHILD=r'''
import torch, time, sys
name=sys.argv[1]; mode=sys.argv[2]; n=int(sys.argv[3])
t=None
for i in range(torch.cuda.device_count()):
    if name in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"
if mode=="tf32":
    torch.backends.cuda.matmul.allow_tf32=True
    a=torch.randn(n,n,device=dev)*0.5; b=torch.randn(n,n,device=dev)*0.5
    c=a@b.t(); torch.cuda.synchronize(); print(f"RUNS tf32 {n}^3",flush=True)
else:
    a=torch.randn(n,n,device=dev,dtype=torch.float64)*0.5; b=torch.randn(n,n,device=dev,dtype=torch.float64)*0.5
    c=a@b; torch.cuda.synchronize(); print(f"RUNS fp64 {n}^3",flush=True)
print("CHILD DONE",flush=True)
'''
for card,match in (("5700xt","5700"),("igpu","Ryzen 9")):
    for mode in ("tf32","fp64"):
        for n in (4096,8192):
            p=subprocess.run([sys.executable,"-c",CHILD,match,mode,str(n)],capture_output=True,text=True,timeout=600)
            out=(p.stdout or "")+(p.stderr or "")
            ran=out.count("RUNS ")
            cells+=ran
            tail=out.strip().splitlines()[-1][:200] if out.strip() else ""
            print(f"ISOLATED {card} {mode} {n}^3: rc={p.returncode} runs={ran} tail={tail}",flush=True)
            for line in out.splitlines():
                if line.startswith("RUNS"): print(f"  {card} {line}",flush=True)
print(f"CELLS {cells}")
