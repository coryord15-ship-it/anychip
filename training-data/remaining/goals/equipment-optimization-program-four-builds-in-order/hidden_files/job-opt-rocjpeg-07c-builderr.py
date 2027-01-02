#!/usr/bin/env python3
# rocJPEG/rocDecode job 07c: recompile the grade caller, full error output.
import os, subprocess
try: os.nice(10)
except Exception: pass
def out(s=""): print(s, flush=True)
def run(cmd, timeout=300):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash")
        return r.returncode, ((r.stdout or "") + (r.stderr or "")).strip()
    except Exception as ex:
        return -9, f"ERR {ex}"
rc, o = run("/opt/rocm/lib/llvm/bin/amdclang++ -x hip -I~/rocjpeg-install/include -I/opt/rocm/include ~/rocjpeg-grade.cpp -o ~/rocjpeg-grade-bin -L~/rocjpeg-install/lib -lrocjpeg -Wl,-rpath,~/rocjpeg-install/lib 2>&1 | grep -vE 'warning:|note:|^ *[0-9]+ \\||^ *\\^|expanded from' | head -25; ls -la ~/rocjpeg-grade-bin 2>/dev/null || echo STILL_FAILED")
out(f"rc={rc}\n" + o)
out("[done] rocjpeg-07c-builderr")
