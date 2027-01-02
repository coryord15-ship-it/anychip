#!/usr/bin/env python3
import os, subprocess
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def run(cmd, timeout=600):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash")
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -9, f"ERR {ex}"
W="~/htdiag"
run(f"mkdir -p {W}; printf '#include \"ck/utility/common_header.hpp\"\\nint main(){{return 0;}}\\n' > {W}/t.cpp; cat {W}/t.cpp")
for a in ["gfx1010","gfx1036","gfx1201","gfx942"]:
    rc,o=run(f"cd {W} && timeout 300 /opt/rocm/bin/hipcc -c -I/opt/rocm/include -o t-{a}.o t.cpp --offload-arch={a} 2>&1 | grep -E 'error:' | head -3; echo COMPILE_RC=${{PIPESTATUS[0]}}", timeout=360)
    out(f"=== {a} ===\n{o.strip()[-700:]}")
print("[done] htdiag-perarch", flush=True)
