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
W="~/sweep/c2"
run("for a in 0000:07:00.0 0000:07:00.1; do echo on | sudo -n tee /sys/bus/pci/devices/$a/power/control >/dev/null 2>&1; echo \"$a control=$(cat /sys/bus/pci/devices/$a/power/control)\"; done")
rc,o=run("grep -n 'hiptensorCreate(\\|hiptensorInit\\|CreateOperationDescriptor\\|hiptensorCreateContraction' /opt/rocm/include/hiptensor/*.h | head -12; grep -n 'HIPTENSOR_PLAN_ATTR' /opt/rocm/include/hiptensor/hiptensor_types.h | head; grep -n 'typedef struct' -A8 /opt/rocm/include/rpp/rppdefs.h | grep -B1 -A8 'RoiXywh' | head -14; grep -rn 'GPU_SUPPORT' /opt/rocm/include/rpp/rpp_backend.h /opt/rocm/include/rpp/rppt.h 2>/dev/null | head -6; sed -n '/hiptensorCreateOperationDescriptor/,+16p' /opt/rocm/include/hiptensor/hiptensor.h | head -20")
out("API3 "+o[:4500])
out("[done] fix2-probe")
