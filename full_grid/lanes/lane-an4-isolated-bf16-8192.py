#!/usr/bin/env python3
"""Lane AN4: 5700 XT + iGPU isolated BF16 (focus format) GEMM attempts at 8192, subprocess-isolated per card (segfault contained). Full-grid run."""
import subprocess, sys
cells=0
CHILD="""
import sys, time, torch
idx=int(sys.argv[1]); n=8192
a=torch.randn(n,n,device=f"cuda:{idx}",dtype=torch.bfloat16)*0.5
b=torch.randn(n,n,device=f"cuda:{idx}",dtype=torch.bfloat16)*0.5
t0=time.perf_counter()
for _ in range(3): c=a@b
torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/3
print(f"CHILD-RUNS bf16 {n}^3: {2.0*n**3/secs/1e12:.3f} TFLOP/s")
"""
open("/tmp/an4_child.py","w").write(CHILD)
import torch
for i in range(torch.cuda.device_count()):
    name=torch.cuda.get_device_name(i)
    if "9070" in name: continue
    try:
        p=subprocess.run([sys.executable,"/tmp/an4_child.py",str(i)], capture_output=True, text=True, timeout=600)
        out=(p.stdout+p.stderr).strip().replace("\n"," ")[:300]
        if p.returncode==0 and "CHILD-RUNS" in p.stdout:
            print(f"RUNS isolated-bf16-8192 dev{i} {name}: {p.stdout.strip()}", flush=True); cells+=1
        else:
            print(f"WONT isolated-bf16-8192 dev{i} {name}: rc={p.returncode} {out}", flush=True); cells+=1
    except Exception as e:
        print(f"WONT isolated-bf16-8192 dev{i} {name}: {type(e).__name__}: {str(e)[:200]}", flush=True); cells+=1
print(f"CELLS {cells}")
