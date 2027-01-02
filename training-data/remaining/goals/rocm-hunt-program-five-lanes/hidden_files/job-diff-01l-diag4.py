#!/usr/bin/env python3
"""Lane5 probe1 diag4: check exactly what bytes gen wrote for s0 A/B vs regenerated arrays."""
import os, subprocess
os.nice(10)
WD="~/hunt-diff"
code=r"""
import numpy as np
M,N,K=224,2048,2048
rng=np.random.default_rng(20261214+0)
A=rng.uniform(-1,1,size=(M,K)).astype(np.float16)
B=rng.uniform(-1,1,size=(K,N)).astype(np.float16)
fa=np.fromfile("~/hunt-diff/s0_A.bin",dtype=np.float16)
fb=np.fromfile("~/hunt-diff/s0_B.bin",dtype=np.float16)
print("A file == C order:", np.array_equal(fa, A.reshape(-1)))
print("A file == F order:", np.array_equal(fa, np.array(A,order="F").reshape(-1,order="F")) if False else np.array_equal(fa, A.T.reshape(-1)))
print("B file == C order:", np.array_equal(fb, B.reshape(-1)))
print("B file == F order(transposed flat):", np.array_equal(fb, B.T.reshape(-1)))
ref=np.fromfile("~/hunt-diff/s0_ref.bin",dtype=np.float64)
R=(A.astype(np.float64)@B.astype(np.float64))
print("ref file == C order:", np.array_equal(ref, R.reshape(-1)))
print("ref file == F order:", np.array_equal(ref, R.T.reshape(-1)))
"""
open(f"{WD}/diag4.py","w").write(code)
q=subprocess.run(["/usr/bin/python3",f"{WD}/diag4.py"],capture_output=True,text=True,timeout=600)
print(q.stdout); print(q.stderr[-800:])
print("DIAG4 DONE", flush=True)
