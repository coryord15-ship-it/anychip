#!/usr/bin/env python3
import os, subprocess, time
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def run(cmd, timeout=600, env=None):
    e=dict(os.environ); e.update(env or {})
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e, executable="/bin/bash")
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -9, f"ERR {ex}"
W="~/sweep/c2"
rc,o=run("strings /opt/rocm/lib/libhiptensor.so.0.1.70204 | grep -i 'unsupported host device' | head -3; strings /opt/rocm/lib/libhiptensor.so.0.1.70204 | grep -i 'Cannot proceed' | head -3; ls /opt/rocm/lib/libdevice_gemm_operations.a >/dev/null && echo CKSTATIC_PRESENT")
out("STR "+o[:800])
for sub,arch,env in [("9070","gfx1201",{"TENSILE_AUTO_GSU_ALGO":"1"}),("5700","gfx1010",{}),("Graphics","gfx1036",{"HSA_OVERRIDE_GFX_VERSION":"10.3.6"})]:
    rc,o=run(f"timeout 120 {W}/ht '{sub}' '{arch}'; echo RUN_RC=$?", timeout=180, env=env)
    out(f"RUN ht {arch} FULL: {o.strip()[-1200:]}")
out("[done] htdiag")
