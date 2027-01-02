#!/usr/bin/env python3
import os, subprocess
os.nice(10)
def run(cmd, timeout=600):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return ((p.stdout or "") + (p.stderr or "")).strip()
L = "/opt/rocm/lib/rocblas/library"
print("FILES CONTAINING MT128x128x32_MI16x16 (rocblas lib):")
print(run(f"grep -a -l 'MT128x128x32_MI16x16' {L}/* 2>/dev/null | head -20"))
print("FILES CONTAINING SAV_UserArgs (rocblas lib):")
print(run(f"grep -a -l 'SAV_UserArgs' {L}/* 2>/dev/null | head -20"))
print("SAME IN HIPBLASLT LIB (contrast):")
print(run("grep -a -l 'MT128x128x32_MI16x16' /opt/rocm/lib/hipblaslt/library/* 2>/dev/null | head -5"))
print("BETA HEADER get_solutions signature:")
print(run("sed -n '40,170p' /opt/rocm/include/rocblas/internal/rocblas-beta.h"))
print("DONE")
