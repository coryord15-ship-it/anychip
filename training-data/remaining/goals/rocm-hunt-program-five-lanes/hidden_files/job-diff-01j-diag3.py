#!/usr/bin/env python3
"""Lane5 probe1 diag3: correlation / match-fraction of saved s0 D against candidate products."""
import os, subprocess
os.nice(10)
WD="~/hunt-diff"
code=r"""
import numpy as np
M,N,K=224,2048,2048
Araw=np.fromfile("~/hunt-diff/s0_A.bin",dtype=np.float16).astype(np.float64)
Braw=np.fromfile("~/hunt-diff/s0_B.bin",dtype=np.float16).astype(np.float64)
Dall=np.fromfile("~/hunt-diff/s0_D.bin",dtype=np.float32)
print("D file floats:", Dall.size, "expected per rep:", M*N)
D=Dall[:M*N].astype(np.float64)
def mats(raw,r,c):
    return {"F":raw.reshape((r,c),order="F"),"C":raw.reshape((r,c),order="C")}
Aopts={}
for nm,base in [("A(MK)",mats(Araw,M,K)),("A(KM)",mats(Araw,K,M))]:
    for o,Ao in base.items(): Aopts[f"{nm}{o}"]=Ao; Aopts[f"{nm}{o}T"]=Ao.T
Bopts={}
for nm,base in [("B(KN)",mats(Braw,K,N)),("B(NK)",mats(Braw,N,K))]:
    for o,Bo in base.items(): Bopts[f"{nm}{o}"]=Bo; Bopts[f"{nm}{o}T"]=Bo.T
res=[]
for an,A in Aopts.items():
    for bn,B in Bopts.items():
        if A.shape[1]!=B.shape[0]: continue
        ref=A@B
        for ordname,flat in [("F",np.array(ref,order="F").reshape(-1)),("C",ref.reshape(-1))]:
            if flat.shape!=D.shape: continue
            err=np.abs(D-flat); scale=np.max(np.abs(flat))
            frac=np.mean(err < 1e-2*scale + 0.05)
            corr=np.corrcoef(D,flat)[0,1]
            res.append((frac,corr,f"{an} @ {bn} {ordname}"))
res.sort(reverse=True)
for f,c,n in res[:8]: print(f"fracmatch {f:.4f} corr {c:.4f}  {n}")
"""
open(f"{WD}/diag3.py","w").write(code)
q=subprocess.run(["/usr/bin/python3",f"{WD}/diag3.py"],capture_output=True,text=True,timeout=900)
print(q.stdout); print(q.stderr[-800:])
print("DIAG3 DONE", flush=True)
