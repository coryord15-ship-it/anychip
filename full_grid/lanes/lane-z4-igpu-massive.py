#!/usr/bin/env python3
"""Lane Z4: iGPU massive isolated attempts - each (dtype,size) cell in its OWN subprocess so segfaults record as that cell's WONT. Sizes 4096/8192 on shared RAM; dtypes fp32/fp16/bf16/fp64/int8. Torch names the iGPU 'AMD Ryzen 9 9900X3D 12-Core Processor' - pick by the 9900X3D needle. Full-grid run."""
import subprocess, sys
CHILD=r"""
import time, torch, sys
needle, dtname, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
dt=getattr(torch, dtname); target=None
for i in range(torch.cuda.device_count()):
    if needle in torch.cuda.get_device_name(i): target=i
dev=f"cuda:{target}"
if dtname in ("int8","uint8","int16","int32","int64"):
    lo=0 if dtname=="uint8" else -8
    a=torch.randint(lo,8,(n,n),device=dev,dtype=dt); b=torch.randint(lo,8,(n,n),device=dev,dtype=dt)
else:
    a=torch.randn(n,n,device=dev,dtype=dt); b=torch.randn(n,n,device=dev,dtype=dt)
c=a@b; torch.cuda.synchronize()
t0=time.perf_counter()
for _ in range(3): c=a@b
torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/3
print(f"TF {2.0*n**3/secs/1e12:.3f}")
"""
cells=0
for dtname in ("float32","float16","bfloat16","float64","int8"):
    for n in (4096,8192):
        try:
            p=subprocess.run([sys.executable,"-c",CHILD,"9900X3D",dtname,str(n)],capture_output=True,text=True,timeout=900)
        except subprocess.TimeoutExpired:
            print(f"WONT igpu massive {dtname} {n}^3: timeout 900s",flush=True); continue
        out=(p.stdout or "")+(p.stderr or ""); tf=None
        for line in out.splitlines():
            if line.startswith("TF "): tf=line.split()[1]
        if p.returncode==0 and tf:
            print(f"RUNS igpu massive {dtname} {n}^3: {tf} TFLOP/s",flush=True); cells+=1
        else:
            tail=[l for l in out.strip().splitlines() if l.strip()]
            why=tail[-1][:300] if tail else f"rc={p.returncode} no output"
            print(f"WONT igpu massive {dtname} {n}^3: rc={p.returncode} {why}",flush=True)
print(f"CELLS {cells}")
