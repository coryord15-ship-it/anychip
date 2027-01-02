#!/usr/bin/env python3
"""Survey B6d: correct the compute-type enum (7.2.4 uses hipblas-common
HIPBLAS_COMPUTE_32F), rebuild proof_tn, rerun the torch-shape probe."""
import os, subprocess
os.nice(10)
HOME = "~"
D = f"{HOME}/survey/b"
def out(s=""): print(s, flush=True)
def run(cmd, timeout=900, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
src = open(f"{D}/proof_tn.cpp").read()
src = src.replace("HIPBLASLT_COMPUTE_TYPE_INVALID", "HIPBLAS_COMPUTE_32F")
open(f"{D}/proof_tn.cpp", "w").write(src)
rc, o = run(f"cd {D} && /opt/rocm/bin/hipcc -O3 --offload-arch=gfx1201 proof_tn.cpp -o proof_tn -lhipblaslt 2>&1 | grep -E 'error' | head -8; ls -la proof_tn")
out("== build rc=" + str(rc)); out(o[-500:])
env = {"TENSILE_AUTO_GSU_ALGO": "1", "HIP_VISIBLE_DEVICES": "0"}
rc, o = run(f"{D}/proof_tn 1024 2048 2048", timeout=600, env=env)
out(f"== proof_tn 1024 2048 2048 rc={rc}"); out(o[-900:])
out("B6D DONE")
