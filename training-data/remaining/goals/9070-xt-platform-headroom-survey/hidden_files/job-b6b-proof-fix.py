#!/usr/bin/env python3
"""Survey B6b: fix proof_tn API mismatches for ROCm 7.2.4 headers
(heuristic takes 10 args; discover the workspace pref enum name), rebuild, run."""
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
rc, o = run("grep -n 'HIPBLASLT_MATMUL_PREF' /opt/rocm/include/hipblaslt/hipblaslt.h | head -12")
out("== pref enums"); out(o)
src = open(f"{D}/proof_tn.cpp").read()
src = src.replace(", HIPBLASLT_MATMUL_PERF_NONE, pref,", ", pref,")
m = re.search(r"HIPBLASLT_MATMUL_PREF_\w*WORKSPACE\w*", o)
if m:
    src = src.replace("HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES", m.group(0))
    out(f"pref enum -> {m.group(0)}")
else:
    src = re.sub(r".*MatmulPreferenceSetAttribute.*\n", "", src)
    out("pref SetAttribute line dropped (no workspace enum found)")
open(f"{D}/proof_tn.cpp", "w").write(src)
rc, o = run(f"cd {D} && /opt/rocm/bin/hipcc -O3 --offload-arch=gfx1201 proof_tn.cpp -o proof_tn -lhipblaslt 2>&1 | head -12; ls -la proof_tn 2>/dev/null")
out("== build rc=" + str(rc)); out(o[-900:])
env = {"TENSILE_AUTO_GSU_ALGO": "1", "HIP_VISIBLE_DEVICES": "0"}
rc, o = run(f"{D}/proof_tn 1024 2048 2048", timeout=600, env=env)
out(f"== proof_tn 1024 2048 2048 rc={rc}"); out(o[-900:])
out("B6B DONE")
