#!/usr/bin/env python3
"""Lane AD1: isolated per-cell attempts on 5700 XT and iGPU for the FP8 scaled_mm and int_mm families (not yet attempted on these cards), each attempt in a subprocess so a segfault is contained and recorded per cell. WONT text / crash rc is the result. Full-grid run."""
import subprocess, sys
cells=0
CHILD='''
import torch, time, sys
name=sys.argv[1]
t=None
for i in range(torch.cuda.device_count()):
    if name in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"
for dn in ("float8_e4m3fn","float8_e5m2"):
    dt=getattr(torch,dn)
    try:
        n=1024; a=(torch.randn(n,n,device=dev)*0.1).to(dt); b=(torch.randn(n,n,device=dev)*0.1).to(dt)
        sa=torch.tensor(1.0,device=dev); sb=torch.tensor(1.0,device=dev)
        c=torch._scaled_mm(a,b.t(),scale_a=sa,scale_b=sb,out_dtype=torch.float32); torch.cuda.synchronize()
        print(f"RUNS scaled_mm {dn} 1024^3",flush=True)
    except Exception as e: print(f"WONT scaled_mm {dn} 1024^3: {type(e).__name__}: {str(e)[:200]}",flush=True)
try:
    n=1024; a=torch.randint(-8,8,(n,n),device=dev,dtype=torch.int8); b=torch.randint(-8,8,(n,n),device=dev,dtype=torch.int8)
    c=torch._int_mm(a,b); torch.cuda.synchronize()
    print("RUNS int_mm int8 1024^3",flush=True)
except Exception as e: print(f"WONT int_mm int8 1024^3: {type(e).__name__}: {str(e)[:200]}",flush=True)
print("CHILD DONE",flush=True)
'''
for card,match in (("5700xt","5700"),("igpu","Ryzen 9")):
    p=subprocess.run([sys.executable,"-c",CHILD,match],capture_output=True,text=True,timeout=600)
    out=(p.stdout or "")+(p.stderr or "")
    ran=out.count("RUNS scaled_mm")+out.count("RUNS int_mm")
    cells+=ran
    print(f"ISOLATED {card}: rc={p.returncode} runs={ran} tail={out.strip().splitlines()[-1][:200] if out.strip() else ''}",flush=True)
    for line in out.splitlines():
        if line.startswith(("RUNS","WONT")): print(f"  {card} {line}",flush=True)
print(f"CELLS {cells}")
