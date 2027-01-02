#!/usr/bin/env python3
import os, subprocess
os.nice(10)
def run(cmd, timeout=600):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return ((p.stdout or "") + (p.stderr or "")).strip()
print("ldd roc_gemm (blas-related):")
print(run("ldd ~/hunt-picks/roc_gemm | grep -iE 'blas|hip' "))
print("ISA1201 in rocblas lib files:")
print(run("grep -a -l 'ISA1201' /opt/rocm/lib/rocblas/library/* 2>/dev/null | head -10") or "NONE")
print("HSS_BH_Bias_HA_S in hipblaslt lib files:")
print(run("grep -a -l 'HSS_BH_Bias_HA_S' /opt/rocm/lib/hipblaslt/library/* 2>/dev/null | head -10") or "NONE")
print("HSS_BH_Bias_HA_S in rocblas lib files:")
print(run("grep -a -l 'HSS_BH_Bias_HA_S' /opt/rocm/lib/rocblas/library/* 2>/dev/null | head -10") or "NONE")
print("DONE")
