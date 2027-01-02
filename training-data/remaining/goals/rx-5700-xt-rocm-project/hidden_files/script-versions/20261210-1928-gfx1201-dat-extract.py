#!/usr/bin/env python3
"""gfx1201 screening, stage 2d: extract the solution table from the shipped
TensileLibrary_lazy_gfx1201.dat. The .dat is Tensile's serialized library
(msgpack family). Walk its structure: count solutions, list FP16 GEMM
solutions, and find the size->solution mapping for the band shapes.
Exploration with hard time boxes; print everything found.
"""
import subprocess, os

def run(cmd, timeout=240):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -99, f"HANG after {timeout}s"

print("=== file head / type ===", flush=True)
rc, out = run("ls -la /opt/rocm/lib/rocblas/library/TensileLibrary_lazy_gfx1201.dat; file /opt/rocm/lib/rocblas/library/TensileLibrary_lazy_gfx1201.dat; xxd /opt/rocm/lib/rocblas/library/TensileLibrary_lazy_gfx1201.dat | head -5; python3 -c 'import msgpack; print(\"msgpack ok\")' 2>&1")
print(out, flush=True)

print("=== msgpack walk ===", flush=True)
rc, out = run("""python3 << 'EOF'
import msgpack, sys
path = "/opt/rocm/lib/rocblas/library/TensileLibrary_lazy_gfx1201.dat"
try:
    with open(path, "rb") as f:
        data = msgpack.unpack(f, raw=False, strict_map_key=False)
except Exception as e:
    print("unpack failed:", e); sys.exit(0)
def walk(d, depth=0, path="root", maxdepth=3):
    if depth > maxdepth: return
    if isinstance(d, dict):
        print("  "*depth + f"{path}: dict keys={list(d.keys())[:12]}")
        for k in list(d.keys())[:6]:
            walk(d[k], depth+1, str(k), maxdepth)
    elif isinstance(d, list):
        print("  "*depth + f"{path}: list len={len(d)}")
        if d: walk(d[0], depth+1, path+"[0]", maxdepth)
    else:
        print("  "*depth + f"{path}: {type(d).__name__} = {str(d)[:80]}")
walk(data)
EOF""", 240)
print(out, flush=True)
print("DONE_DAT_EXTRACT", flush=True)
