#!/usr/bin/env python3
import os, subprocess
os.nice(10)
def run(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=180)
    return ((p.stdout or "") + (p.stderr or "")).strip()
L = "/opt/rocm/lib/rocblas/library"
print("SUBDIRS:", run(f"find {L} -type d"))
print("LAZY DAT STRINGS:")
print(run(f"strings {L}/TensileLibrary_lazy_gfx1201.dat | head -60"))
print("ALL NON-HSACO FILES (first 60):")
print(run(f"ls {L} | grep -v hsaco | head -60"))
print("COUNT non-hsaco:", run(f"ls {L} | grep -vc hsaco"), "hsaco:", run(f"ls {L} | grep -c hsaco"))
print("FILES MENTIONING 1201 ANYWHERE IN ROCBLAS TREE:")
print(run("find /opt/rocm -name '*1201*' 2>/dev/null | grep -v hipblaslt | head -30"))
print("DONE")
