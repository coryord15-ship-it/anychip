#!/usr/bin/env python3
"""gfx1201 screening, stage 2c: hunt the shipped gfx1201 solution table.
The asm_full source tree has no gfx1201 logic. Find where the gfx1201
Tensile solutions actually live: the installed /opt/rocm library tree,
and anywhere else in the source tree (asm_lite, navi41, gfx12 names).
"""
import subprocess

def run(cmd, timeout=300):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -99, f"HANG after {timeout}s"

print("=== installed rocblas library tree (gfx1201 files) ===", flush=True)
rc, out = run("ls -la /opt/rocm/lib/rocblas/library/ | grep -i '1201\\|navi4' ; echo ---COUNT---; ls /opt/rocm/lib/rocblas/library/ | wc -l; ls /opt/rocm/lib/rocblas/library/ | head -30")
print(out, flush=True)

print("=== any gfx1201 yaml/dat/json under /opt/rocm ===", flush=True)
rc, out = run("find /opt/rocm -iname '*gfx1201*' 2>/dev/null | head -40")
print(out, flush=True)

print("=== source tree: other Logic subdirs ===", flush=True)
rc, out = run("""ls ~/src/rocm-libraries/projects/rocblas/library/src/blas3/Tensile/Logic/;
echo ---;
grep -ril 'gfx1201' ~/src/rocm-libraries/projects/rocblas/library/src/blas3/Tensile/Logic/ 2>/dev/null | head -10;
echo ---NAVI41---;
find ~/src/rocm-libraries/projects/rocblas -iname '*navi41*' 2>/dev/null | head -10;
find ~/src/rocm-libraries -iname '*gfx1201*' 2>/dev/null | head -10""")
print(out, flush=True)
print("DONE_LOGIC_HUNT", flush=True)
