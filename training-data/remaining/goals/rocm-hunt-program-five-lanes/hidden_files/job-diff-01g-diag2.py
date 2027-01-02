#!/usr/bin/env python3
"""Lane5 probe1 diag2: run gsu once, disturb=0, reps=3, then brute-force which product D actually equals."""
import os, subprocess
os.nice(10)
WD="~/hunt-diff"
env=dict(os.environ); env["TENSILE_AUTO_GSU_ALGO"]="1"
p=subprocess.run([f"{WD}/gsu","224","2048","2048","3",f"{WD}/s0","0"],capture_output=True,text=True,timeout=600,env=env,cwd=WD)
print(p.stdout[-800:]); print(p.stderr[-300:])
code=r"""
import numpy as np
M,N,K=224,2048,2048
Araw=np.fromfile("~/hunt-diff/s0_A.bin",dtype=np.float16).astype(np.float64)
Braw=np.fromfile("~/hunt-diff/s0_B.bin",dtype=np.float16).astype(np.float64)
D=np.fromfile("~/hunt-diff/s0_D.bin",dtype=np.float32).reshape((3,M*N))[0].astype(np.float64)
def mats(raw, r, c):
    return {"F": raw.reshape((r,c),order="F"), "C": raw.reshape((r,c),order="C")}
Aopts={}
for nm,A in [("A(MK)",mats(Araw,M,K)),("A(KM)",mats(Araw,K,M))]:
    for o,Ao in A.items(): Aopts[f"{nm}{o}"]=Ao; Aopts[f"{nm}{o}T"]=Ao.T
Bopts={}
for nm,B in [("B(KN)",mats(Braw,K,N)),("B(NK)",mats(Braw,N,K))]:
    for o,Bo in B.items(): Bopts[f"{nm}{o}"]=Bo; Bopts[f"{nm}{o}T"]=Bo.T
best=[]
for an,A in Aopts.items():
    for bn,B in Bopts.items():
        if A.shape[1]!=B.shape[0]: continue
        ref=A@B
        for ordname,flat in [("F",np.array(ref,order="F").reshape(-1)),("C",ref.reshape(-1))]:
            if flat.shape!=D.shape: continue
            err=np.max(np.abs(D-flat))/(np.max(np.abs(flat))+1e-9)
            best.append((err,f"{an} @ {bn} {ordname}"))
best.sort()
for e,n in best[:6]: print(f"{e:.3g}  {n}")
print("D[:6]", D[:6])
"""
open(f"{WD}/diag2.py","w").write(code)
q=subprocess.run(["/usr/bin/python3",f"{WD}/diag2.py"],capture_output=True,text=True,timeout=900)
print(q.stdout); print(q.stderr[-800:])
print("DIAG2 DONE", flush=True)
