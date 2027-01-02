#!/usr/bin/env python3
import os, subprocess
os.nice(10)
def run(cmd, timeout=600):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return ((p.stdout or "") + (p.stderr or "")).strip()
L = "/opt/rocm/lib/rocblas/library"
o = run(f"grep -a -l 'MT128x128x32_MI16x16' {L}/* 2>/dev/null")
print("MT128x128x32_MI16x16 in rocblas lib files:\n" + (o or "NONE"))
o = run(f"grep -a -l 'SAV_UserArgs' {L}/* 2>/dev/null | head -8")
print("SAV_UserArgs files:\n" + (o or "NONE"))
o = run("grep -a -l 'MT128x128x32_MI16x16' /opt/rocm/lib/hipblaslt/library/* 2>/dev/null | head -3")
print("same kernel in hipblaslt lib:\n" + (o or "NONE"))
print("DONE")
