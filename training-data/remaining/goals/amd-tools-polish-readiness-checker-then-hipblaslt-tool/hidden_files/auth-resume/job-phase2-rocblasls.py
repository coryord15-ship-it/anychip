#!/usr/bin/env python3
import os, subprocess
os.nice(10)

def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()

print("=== stock library dir ===")
print(sh("ls /opt/rocm-7.2.4/lib/rocblas/library/ | head -30; "
         "du -sh /opt/rocm-7.2.4/lib/rocblas/library/"))
print("=== gfx1010 install library dir ===")
print(sh("ls ~/rocblas-gfx1010-install/lib/rocblas/library/ "
         "| head -30; "
         "du -sh ~/rocblas-gfx1010-install/lib/rocblas/library/"))
print("=== gfx1010 install lib ===")
print(sh("ls -la ~/rocblas-gfx1010-install/lib/ | "
         "grep -i rocblas"))
print("=== done ===")
