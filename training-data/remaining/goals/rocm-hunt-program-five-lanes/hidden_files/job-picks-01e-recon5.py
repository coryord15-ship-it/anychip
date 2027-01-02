#!/usr/bin/env python3
import os, subprocess
os.nice(10)
def run(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=180)
    return ((p.stdout or "") + (p.stderr or "")).strip()
L = "/opt/rocm/lib/rocblas/library"
print("LAZY STRINGS (file-ish):")
print(run(f"strings {L}/TensileLibrary_lazy_gfx1201.dat | grep -iE 'gfx|fallback|\\.dat|\\.co|Tensile|hsaco' | sort -u | head -40"))
print("LAZY STRINGS total lines:", run(f"strings {L}/TensileLibrary_lazy_gfx1201.dat | wc -l"))
print("KERNEL NAME-ish strings:")
print(run(f"strings {L}/TensileLibrary_lazy_gfx1201.dat | grep -E '^(Cijk|.*Kernel|.*_SGEMM|.*GEMM)' | head -20"))
print("FALLBACK DAT FILES:")
print(run(f"ls {L} | grep fallback | grep -v hsaco | head -30"))
print("GFX942 HH DAT (for size contrast):")
print(run(f"ls -la {L}/*HH*gfx942.dat 2>/dev/null | head -5; ls {L} | grep -c gfx942"))
print("msgpack avail:")
print(run("python3 -c 'import msgpack; print(msgpack.version)' 2>&1; ~/tensile-venv/bin/python -c 'import msgpack; print(msgpack.version)' 2>&1 | head -1"))
print("DONE")
