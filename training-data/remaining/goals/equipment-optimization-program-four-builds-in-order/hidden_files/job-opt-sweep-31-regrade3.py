#!/usr/bin/env python3
import os, subprocess, time, json
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=900, env=None):
    e=dict(os.environ); e.update(env or {})
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e, executable="/bin/bash")
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -9, f"ERR {ex}"
run("for a in 0000:07:00.0 0000:07:00.1; do echo on | sudo -n tee /sys/bus/pci/devices/$a/power/control >/dev/null 2>&1; echo \"$a control=$(cat /sys/bus/pci/devices/$a/power/control)\"; done")
rc,o=run("find /opt/rocm -name 'libomp.so*' 2>/dev/null | head -3; nm -D ~/rpp-sweep-install/lib/librpp.so 2>/dev/null | grep -i 'brightness' | head -5; nm -D ~/rpp-sweep-install/lib/librpp.so 2>/dev/null | grep -c ' T '; ls ~/rpp-sweep-install/lib/")
out("PROBES "+o[:1200])
W="~/sweep/rem2"
rc,o=run("find /opt/rocm -name 'libomp.so*' 2>/dev/null | head -1")
ompdir=o.strip().rsplit("/",1)[0] if o.strip() else ""
out("OMPDIR "+ompdir)
for vis,arch,extra in [("1","gfx1010",{}),("2","gfx1036",{"HSA_OVERRIDE_GFX_VERSION":"10.3.6"})]:
    env={"HIP_VISIBLE_DEVICES":vis, "LD_LIBRARY_PATH": f"{ompdir}:~/rocalution-sweep-install/lib:~/rocsparse-gfx1010-install/lib:~/rocblas-gfx1010-install/lib:/opt/rocm/lib"}; env.update(extra)
    rc,o=run(f"{W}/probe", timeout=60, env=env); out(f"PROBE spmv-side {arch}: {o.strip()[-140:]}")
    hb(f"regrade spmv {arch}")
    rc,o=run(f"timeout 240 {W}/spmv-side {W}/tri64.mtx 2>&1 | tail -8; echo RUN_RC=${{PIPESTATUS[0]}}", timeout=300, env=env)
    out(f"REGRADE spmv {arch}: {o.strip()[-1300:]}")
out("[done] regrade3")
