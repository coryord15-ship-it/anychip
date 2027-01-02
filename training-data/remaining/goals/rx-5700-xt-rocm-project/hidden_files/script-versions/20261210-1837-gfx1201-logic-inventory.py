#!/usr/bin/env python3
"""gfx1201 screening, stage 2b-i: inventory AMD's shipped gfx1201 FP16 logic.
Find the logic YAML for gfx1201 in the source tree, and for the band shapes
(M in {512,640,768,896,1024,2048}, N=2048, K=2048, FP16 NN) determine how
many shipped solutions' size predicates cover each shape, and which solution
index the logic currently PICKS for each shape. Pure file work, no GPU.
"""
import subprocess, os, glob, re

def run(cmd, timeout=300):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -99, f"HANG after {timeout}s"

print("=== locate gfx1201 logic ===", flush=True)
rc, out = run("""ls ~/src/rocm-libraries/projects/rocblas/library/src/blas3/Tensile/Logic/asm_full/ | cat;
echo ---;
find ~/src/rocm-libraries/projects/rocblas -iname '*1201*' -name '*.yaml' 2>/dev/null | head -10;
find ~/src/rocm-libraries/projects/rocblas -iname '*aquavanjaram*' -maxdepth 8 -type d 2>/dev/null | head""")
print(out, flush=True)

rc, out = run("""grep -ril 'gfx1201' ~/src/rocm-libraries/projects/rocblas/library/src/blas3/Tensile/Logic/asm_full/ 2>/dev/null | grep -i 'aik.*[Ff]16\\|_h_\\|FP16\\|half' | head -5;
echo ---ALL-GFX1201-LOGIC---;
grep -ril 'gfx1201' ~/src/rocm-libraries/projects/rocblas/library/src/blas3/Tensile/Logic/asm_full/ 2>/dev/null | head -12""")
print(out, flush=True)
print("DONE_LOGIC_INVENTORY", flush=True)
