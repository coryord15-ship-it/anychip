#!/usr/bin/env python3
import os, subprocess
os.nice(10)
def run(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
    return ((p.stdout or "") + (p.stderr or "")).strip()
print("VERSION:", run("cat /opt/rocm/.info/version"))
print("LAZY DAT:", run("ls -la /opt/rocm/lib/rocblas/library/TensileLibrary_lazy_gfx1201.dat"))
print("LIB TOTAL:", run("du -sh /opt/rocm/lib/rocblas/library/ | cut -f1"), "files:", run("find /opt/rocm/lib/rocblas/library/ -type f | wc -l"))
print("GFX1201 NAMES:")
print(run("ls /opt/rocm/lib/rocblas/library/ | grep gfx1201 | grep -v hsaco"))
print("OTHER ARCH LAZY:", run("ls /opt/rocm/lib/rocblas/library/ | grep -E 'lazy.*dat' | head -20"))
print("ROCBLAS SO:", run("ls -la /opt/rocm/lib/librocblas.so*; grep -a -o 'rocBLAS [0-9.]*' /opt/rocm/lib/librocblas.so | head -2"))
print("TORCH VENV:", run("~/torch1201-venv/bin/python -c 'import torch; print(torch.__version__); print(torch.version.hip)' 2>&1 | head -3"))
print("DONE")
