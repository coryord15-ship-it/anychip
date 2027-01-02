#!/usr/bin/env python3
"""Recon 2 for screening: which BLAS API does the existing bench.cpp
harness use, is there a hipblaslt-bench, and what gfx1201 files does
the hipblaslt library dir hold (the override target)?
"""
import subprocess

def run(cmd, timeout=120):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -99, f"HANG after {timeout}s"

rc, out = run("""echo ===BENCH-API===; grep -nE 'hipblasLt|rocblas|hipblas' ~/joe-link/gap-probe/bench.cpp | head -25; echo ===BENCH-MAIN-ARGS===; grep -nE 'argv|AlgoGetHeuristic|heuristic' ~/joe-link/gap-probe/bench.cpp | head -15""")
print(out, flush=True)
rc, out = run("""echo ===HIPBLASLT-BENCH===; ls /opt/rocm/bin/ | grep -i blas; echo ===HIPBLASLT-LIB===; ls /opt/rocm/lib/hipblaslt/library/ 2>/dev/null | grep -i 'gfx1201' | head -12; echo ===HIPBLASLT-LIB-COUNT===; ls /opt/rocm/lib/hipblaslt/library/ 2>/dev/null | wc -l""")
print(out, flush=True)
print("DONE_SCREEN_RECON2", flush=True)
