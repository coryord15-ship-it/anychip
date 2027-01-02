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
W="~/sweep/rem2"; run(f"mkdir -p {W}")
run("for a in 0000:07:00.0 0000:07:00.1; do echo on | sudo -n tee /sys/bus/pci/devices/$a/power/control >/dev/null 2>&1; echo \"$a control=$(cat /sys/bus/pci/devices/$a/power/control)\"; done")
rc,o=run("find ~/src/rocm-libraries/projects/hipsparselt -name '*.cpp' | grep -i -E 'sample|example|client' | head -8; ls ~/src/rocm-libraries/projects/hipsparselt/; find ~/src/rocm-libraries/projects/rocalution -name '*.cpp' | grep -i -E 'example|sample' | head -8; ls ~/src/rocm-libraries/projects/rocalution/ 2>/dev/null")
out("SRC "+o[:2500])
rc,o=run("grep -n 'hipsparseLtMatmul\\b\\|hipsparseLtCreate\\|hipsparseLtDenseDescriptorInit\\|hipsparseLtStructuredDescriptorInit\\|hipsparseLtMatmulPlanInit\\|hipsparseLtMatmulAlgSelectionInit\\|hipsparseLtGetAlgByIndex\\|hipsparseLtDenseToCompressed\\|hipsparseLtMatmulSearch' /opt/rocm/include/hipsparse/hipsparselt.h 2>/dev/null | head; ls /opt/rocm/include/hipsparselt/; grep -n 'hipsparseLtMatmul(' -A16 /opt/rocm/include/hipsparselt/hipsparselt.h | head -22")
out("LTAPI "+o[:3000])
out("[done] remainder3-probe")
