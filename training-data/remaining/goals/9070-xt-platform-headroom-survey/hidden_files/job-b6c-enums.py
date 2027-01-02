#!/usr/bin/env python3
"""Survey B6c: grep the 7.2.4 hipblaslt header for the exact compute-type enum
names, patch proof_tn, rebuild showing only error lines, run."""
import os, re, subprocess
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
rc, o = run("grep -n 'HIPBLASLT_COMPUTE' /opt/rocm/include/hipblaslt/hipblaslt.h | head -15; grep -n 'hipblasLtMatmulDescCreate' /opt/rocm/include/hipblaslt/hipblaslt.h | head -3")
out("== compute enums + desc create decl"); out(o)
src = open(f"{D}/proof_tn.cpp").read()
names = re.findall(r"HIPBLASLT_COMPUTE_\w+", o)
plain = [n for n in names if n in ("HIPBLASLT_COMPUTE_F32", "HIPBLASLT_COMPUTE_F32_FAST_16BF", "HIPBLASLT_COMPUTE_F32_FAST_16F")]
if "HIPBLASLT_COMPUTE_F32" not in names and names:
    src = src.replace("HIPBLASLT_COMPUTE_F32", names[0])
    out(f"compute enum -> {names[0]}")
open(f"{D}/proof_tn.cpp", "w").write(src)
rc, o = run(f"cd {D} && /opt/rocm/bin/hipcc -O3 --offload-arch=gfx1201 proof_tn.cpp -o proof_tn -lhipblaslt 2>&1 | grep -E 'error' | head -8; ls -la proof_tn 2>/dev/null")
out("== build rc=" + str(rc)); out(o[-900:])
env = {"TENSILE_AUTO_GSU_ALGO": "1", "HIP_VISIBLE_DEVICES": "0"}
rc, o = run(f"{D}/proof_tn 1024 2048 2048", timeout=600, env=env)
out(f"== proof_tn 1024 2048 2048 rc={rc}"); out(o[-900:])
out("B6C DONE")
