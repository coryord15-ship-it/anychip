#!/usr/bin/env python3
"""BLIS route diagnostic (job09g): three call variants in subprocesses
(a crash in one cannot kill the diagnostic):
 1. BLAS ABI + Fortran hidden string lengths appended.
 2. BLAS ABI + c_char_p transpose args.
 3. Native BLIS C API (bli_init + bli_sgemm, row-major strides).
Each computes a 256^3 sgemm and verifies against numpy."""
import json, os, subprocess, time

def hb(msg):
    print(f"[hb {time.strftime('%H:%M:%S')}] {msg}", flush=True)

ACT = "~/joe-link/activity.json"
def activity(state):
    try:
        with open(ACT, "w") as f:
            json.dump({"device": "9900X3D (cpu)", "working_on": "BLIS call-variant diagnostic",
                       "started": time.strftime("%I:%M %p"), "state": state,
                       "progress": "step 1 of 1 - diagnostic"}, f)
    except Exception:
        pass

activity("running")
COMMON = """
import ctypes, numpy as np
np.random.seed(1)
n=256
A=np.ascontiguousarray(np.random.rand(n,n),dtype=np.float32)
B=np.ascontiguousarray(np.random.rand(n,n),dtype=np.float32)
Cref=A@B
blis=ctypes.CDLL("/lib/x86_64-linux-gnu/libblis.so.4")
"""
V1 = COMMON + """
C=np.zeros((n,n),dtype=np.float32)
alpha=ctypes.c_float(1.0); beta=ctypes.c_float(0.0); tn=ctypes.c_char(b"N")
blis.sgemm_(ctypes.byref(tn), ctypes.byref(tn), ctypes.c_int(n), ctypes.c_int(n), ctypes.c_int(n),
  ctypes.byref(alpha), B.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(n),
  A.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(n), ctypes.byref(beta),
  C.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(n), ctypes.c_size_t(1), ctypes.c_size_t(1))
print("V1 maxerr", float(np.max(np.abs(C-Cref))))
"""
V2 = COMMON + """
C=np.zeros((n,n),dtype=np.float32)
alpha=ctypes.c_float(1.0); beta=ctypes.c_float(0.0)
blis.sgemm_(ctypes.c_char_p(b"N"), ctypes.c_char_p(b"N"), ctypes.c_int(n), ctypes.c_int(n), ctypes.c_int(n),
  ctypes.byref(alpha), B.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(n),
  A.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(n), ctypes.byref(beta),
  C.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(n))
print("V2 maxerr", float(np.max(np.abs(C-Cref))))
"""
V3 = COMMON + """
blis.bli_init()
C=np.zeros((n,n),dtype=np.float32)
alpha=ctypes.c_float(1.0); beta=ctypes.c_float(0.0)
# bli_sgemm(transa, transb, m, n, k, alpha, a, rsa, csa, b, rsb, csb, beta, c, rsc, csc); 0 = BLIS_NO_TRANSPOSE
blis.bli_sgemm(ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(n), ctypes.c_int(n), ctypes.c_int(n),
  ctypes.byref(alpha), A.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(n), ctypes.c_int(1),
  B.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(n), ctypes.c_int(1), ctypes.byref(beta),
  C.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(n), ctypes.c_int(1))
print("V3 maxerr", float(np.max(np.abs(C-Cref))))
blis.bli_finalize()
"""
for name, code in (("V1 blas+hidden-lengths", V1), ("V2 blas+char_p", V2), ("V3 native bli_sgemm", V3)):
    r = subprocess.run(["/usr/bin/python3", "-c", code], capture_output=True, text=True, timeout=120)
    hb(f"{name}: rc={r.returncode} out={r.stdout.strip()} err={r.stderr.strip()[-160:]}")
hb("BLIS DIAG DONE")
activity("done")
