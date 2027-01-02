#!/usr/bin/env python3
"""gfx1201 screening, stage 2e: parse the lazy library index.
The .dat IS msgpack; python lacks the module. Install it to a local dir,
unpack TensileLibrary_lazy_gfx1201.dat, and dump every row: the problem
type predicates and which per-type library file each row points to.
"""
import subprocess, os

WORK = "~/joe-link/gap-probe"
def run(cmd, timeout=240):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=WORK)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -99, f"HANG after {timeout}s"

rc, out = run("pip install --target pylibs msgpack 2>&1 | tail -2; ls /opt/rocm/lib/rocblas/library/ | grep -i 'gfx1201' | head -30", 300)
print(out, flush=True)

rc, out = run("""PYTHONPATH=pylibs python3 << 'EOF'
import msgpack
with open("/opt/rocm/lib/rocblas/library/TensileLibrary_lazy_gfx1201.dat","rb") as f:
    data = msgpack.unpack(f, raw=False, strict_map_key=False)
print("top keys:", list(data.keys()))
print("solutions entries:", len(data.get("solutions", {})))
lib = data.get("library", {})
print("library type:", lib.get("type"))
rows = lib.get("rows", [])
print("rows:", len(rows))
for i, row in enumerate(rows):
    pred = row.get("predicate", {})
    inner = row.get("library", {})
    print(f"row {i}: pred={pred} -> type={inner.get('type')} file={inner.get('filename', inner.get('file', ''))} keys={list(inner.keys())[:8]}")
EOF""", 240)
print(out, flush=True)
print("DONE_DAT_EXTRACT2", flush=True)
