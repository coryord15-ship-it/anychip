#!/usr/bin/env python3
"""Lane5 probe1 diag: figure out the layout permutation of the saved s0 output.
Runs system python3 (numpy) on the box against saved bins; no GPU work."""
import os, subprocess
os.nice(10)
WD="~/hunt-diff"
code=r"""
import numpy as np
M,N,K,reps=224,2048,2048,400
A=np.fromfile("~/hunt-diff/s0_A.bin",dtype=np.float16).reshape((M,K),order="F")
B=np.fromfile("~/hunt-diff/s0_B.bin",dtype=np.float16).reshape((K,N),order="F")
D=np.fromfile("~/hunt-diff/s0_D.bin",dtype=np.float32).reshape((reps,M*N))[0]
cands={
 "A@B F": np.array(A.astype(np.float64)@B.astype(np.float64),order="F").reshape(-1),
 "A@B C": (A.astype(np.float64)@B.astype(np.float64)).reshape(-1),
 "AT@B F": np.array(A.T.astype(np.float64)@B.astype(np.float64),order="F").reshape(-1) if A.T.shape[1]==B.shape[0] else None,
 "B@A F": np.array(B.astype(np.float64)@A.astype(np.float64),order="F").reshape(-1) if B.shape[1]==A.shape[0] else None,
 "A@BT F": np.array(A.astype(np.float64)@B.T.astype(np.float64),order="F").reshape(-1) if A.shape[1]==B.T.shape[0] else None,
}
d=D.astype(np.float64)
for name,ref in cands.items():
    if ref is None or ref.shape!=d.shape: print(name,"skip"); continue
    err=np.max(np.abs(d-ref))/(np.max(np.abs(ref))+1e-9)
    print(name,"maxrel",f"{err:.3g}")
print("D stats", d.min(), d.max(), "nan", np.isnan(d).sum())
"""
open(f"{WD}/diag.py","w").write(code)
p=subprocess.run(["/usr/bin/python3",f"{WD}/diag.py"],capture_output=True,text=True,timeout=600)
print(p.stdout); print(p.stderr[-1000:])
print("DIAG DONE", flush=True)
