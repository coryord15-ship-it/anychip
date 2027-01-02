#!/usr/bin/env python3
"""Lane5 probe1 diag5: one gsu rep (disturb=0, guard=1), then sampled-entry check against file bytes."""
import os, subprocess
os.nice(10)
WD="~/hunt-diff"
env=dict(os.environ); env["TENSILE_AUTO_GSU_ALGO"]="1"
p=subprocess.run([f"{WD}/gsu","224","2048","2048","1",f"{WD}/s0","0"],capture_output=True,text=True,timeout=600,env=env,cwd=WD)
print(p.stdout[-500:]); print(p.stderr[-300:])
code=r"""
import numpy as np
M,N,K=224,2048,2048
Araw=np.fromfile("~/hunt-diff/s0_A.bin",dtype=np.float16).astype(np.float64)
Braw=np.fromfile("~/hunt-diff/s0_B.bin",dtype=np.float16).astype(np.float64)
D=np.fromfile("~/hunt-diff/s0_D.bin",dtype=np.float32)[:M*N].astype(np.float64)
# GPU interpretation: A(i,k)=Araw[k*M+i], B(k,n)=Braw[n*K+k], D(i,n)=D[n*M+i]
rng=np.random.default_rng(7)
bad=0
for t in range(16):
    i=int(rng.integers(M)); n=int(rng.integers(N))
    ref=float(Araw[[k*M+i for k in range(K)]] @ Braw[[n*K+k for k in range(K)]])
    got=D[n*M+i]
    err=abs(got-ref)
    if err>0.5: bad+=1
    if t<6: print(f"i={i} n={n} got {got:.3f} ref {ref:.3f} err {err:.3g}")
print("SAMPLED BAD", bad, "/16")
"""
open(f"{WD}/diag5.py","w").write(code)
q=subprocess.run(["/usr/bin/python3",f"{WD}/diag5.py"],capture_output=True,text=True,timeout=600)
print(q.stdout); print(q.stderr[-800:])
print("DIAG5 DONE", flush=True)
