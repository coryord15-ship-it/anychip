#!/usr/bin/env python3
"""gfx1201 screening, stage 2f: walk the lazy index's ProblemMap to the FP16
(HH) per-type library for gfx1201, unpack it, and dump its structure:
solution count, solution names sample, and the matching-table shape.
"""
import subprocess, os

WORK = "~/joe-link/gap-probe"
def run(cmd, timeout=240):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=WORK)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -99, f"HANG after {timeout}s"

rc, out = run("""ls /opt/rocm/lib/rocblas/library/ | grep 'gfx1201' | grep '\\.dat' ; echo ---HH---; ls -la /opt/rocm/lib/rocblas/library/*HH*gfx1201*.dat 2>/dev/null""", 60)
print(out, flush=True)

rc, out = run("""PYTHONPATH=pylibs python3 << 'EOF'
import msgpack, glob
# 1) walk the lazy ProblemMap
with open("/opt/rocm/lib/rocblas/library/TensileLibrary_lazy_gfx1201.dat","rb") as f:
    lazy = msgpack.unpack(f, raw=False, strict_map_key=False)
pmap = lazy["library"]["rows"][0]["library"]
print("ProblemMap property:", pmap.get("property"))
m = pmap.get("map", {})
print("map entries:", len(m))
for k in list(m.keys())[:40]:
    v = m[k]
    print(" key:", str(k)[:90], "->", str(v)[:120])
EOF""", 240)
print(out, flush=True)
print("DONE_HH_TABLE", flush=True)
