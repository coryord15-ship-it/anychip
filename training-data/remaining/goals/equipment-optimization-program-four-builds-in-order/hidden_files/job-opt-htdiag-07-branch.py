#!/usr/bin/env python3
import os, subprocess
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def run(cmd, timeout=300):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash")
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -9, f"ERR {ex}"
print("[hb] ck.hpp lines 74-90 ONLY", flush=True)
rc,o=run("awk 'NR>=74 && NR<=90 {printf \"%d: %s\\n\", NR, $0}' /opt/rocm/include/ck/ck.hpp")
out(o)
print("[hb] predefined gfx macros per arch (device pass)", flush=True)
for a in ["gfx1010","gfx1036","gfx1201","gfx942"]:
    rc,o=run(f"echo '' | /opt/rocm/lib/llvm/bin/clang -x hip --offload-arch={a} --cuda-device-only -dM -E - 2>/dev/null | grep -E '__gfx[0-9_]*__' | sort | tr '\\n' ' '; echo")
    out(f"{a}: {o.strip()[:400]}")
print("[done] htdiag-branch", flush=True)
