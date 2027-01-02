#!/usr/bin/env python3
"""Recon for shipped-kernel screening: what does rocblas-bench offer for
solution iteration, what's in the gfx1201 library, and what harness did
the stage-1 probe use? Facts first, then the screening design.
"""
import subprocess

def run(cmd, timeout=120):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -99, f"HANG after {timeout}s"

rc, out = run("""echo ===BENCH-WHICH===; ls -la /opt/rocm/bin/rocblas-bench 2>/dev/null; find ~/src/rocm-libraries -name 'rocblas-bench' -type f 2>/dev/null | head -3; echo ===BENCH-HELP===; /opt/rocm/bin/rocblas-bench --help 2>&1 | grep -iE 'solution|algo|index|tensile' | head -15""")
print(out, flush=True)
rc, out = run("""echo ===LIB-GFX1201===; ls /opt/rocm/lib/rocblas/library/ | grep -i 'gfx1201' | head -20; echo ===GAP-PROBE-DIR===; ls ~/joe-link/gap-probe/ | head -30""")
print(out, flush=True)
print("DONE_SCREEN_RECON", flush=True)
