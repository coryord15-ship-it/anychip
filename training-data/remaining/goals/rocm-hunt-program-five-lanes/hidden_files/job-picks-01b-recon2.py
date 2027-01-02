#!/usr/bin/env python3
"""Lane 3 recon part 2: compact re-print of the sections cut from job 01's tail."""
import os, subprocess
os.nice(10)
def out(s=""): print(s, flush=True)
def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout or "") + (p.stderr or "")
    except Exception as ex:
        return repr(ex)

out("VERSION: " + run("cat /opt/rocm/.info/version 2>/dev/null").strip())
out("ROCM LINK: " + run("readlink -f /opt/rocm; ls -d /opt/rocm-* 2>/dev/null").strip())
o = run("ls /opt/rocm/lib/rocblas/library/ | grep gfx1201")
out(f"GFX1201 FILES ({len(o.strip().splitlines())}):\n" + o)
o = run("du -sh /opt/rocm/lib/rocblas/library/; find /opt/rocm/lib/rocblas/library/ -type f | wc -l; ls /opt/rocm/lib/rocblas/library/ | grep -v gfx | head -40")
out("LIB TOTALS + non-gfx sample:\n" + o)
o = run("ls -la /opt/rocm/lib/rocblas/library/*gfx1201* 2>/dev/null | head -50")
out("GFX1201 SIZES:\n" + o)
o = run("strings /opt/rocm/lib/librocblas.so | grep -E 'ROCBLAS|TENSILE' | grep -iE 'layer|libpath|log|env' | sort -u | head -30")
out("ENV STRINGS:\n" + o)
o = run("grep -rn 'LAYER\\|solution' /opt/rocm/include/rocblas/rocblas.h 2>/dev/null | head; ls /opt/rocm/include/rocblas/ | head -30")
out("INCLUDE:\n" + o)
o = run("ls /opt/rocm/bin | grep -iE 'bench|rocblas'; echo ---; find ~/src/rocm-libraries -maxdepth 4 -name 'rocblas-bench*' 2>/dev/null | head; ls ~/src/rocm-libraries/projects/rocblas/clients/ 2>/dev/null")
out("BENCH:\n" + o)
o = run("f=$(ls /opt/rocm/lib/rocblas/library/ | grep 'gfx1201' | grep -iE 'yaml|dat' | head -1); echo FIRST=$f; ls /opt/rocm/lib/rocblas/library/ | grep gfx1201 | grep -icE 'yaml'; ls /opt/rocm/lib/rocblas/library/ | grep gfx1201 | grep -icE 'dat'; ls /opt/rocm/lib/rocblas/library/ | grep gfx1201 | grep -icE 'hsaco'")
out("FORMAT COUNTS:\n" + o)
out("RECON2 DONE")
