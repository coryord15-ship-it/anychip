#!/usr/bin/env python3
import os, subprocess, time, json
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=1200, env=None):
    e=dict(os.environ); e.update(env or {})
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e, executable="/bin/bash")
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -9, f"ERR {ex}"
W="~/sweep/rem2"
run("for a in 0000:07:00.0 0000:07:00.1; do echo on | sudo -n tee /sys/bus/pci/devices/$a/power/control >/dev/null 2>&1; echo \"$a control=$(cat /sys/bus/pci/devices/$a/power/control)\"; done")
rc,o=run("grep -n 'argv\\|ReadFile\\|main(' ~/src/rocm-libraries/projects/rocalution/clients/samples/simple-spmv.cpp | head; grep -n '#include' ~/src/rocm-libraries/projects/rocalution/clients/samples/simple-spmv.cpp; grep -n 'argv\\|main(\\|verify\\|Verify\\|check' ~/src/rocm-libraries/projects/hipsparselt/clients/samples/example_spmm_strided_batched.cpp | head -12; grep -n '#include' ~/src/rocm-libraries/projects/hipsparselt/clients/samples/example_spmm_strided_batched.cpp | head")
out("SAMPLES "+o[:2500])
# probe binary for visible-device name assert
probe=r'''
#include <hip/hip_runtime.h>
#include <cstdio>
int main(){ hipDeviceProp_t p; hipGetDeviceProperties(&p,0); printf("VISIBLE0 %s arch=%s\n",p.name,p.gcnArchName); return 0; }
'''
open(f"{W}/probe.cpp","w").write(probe)
run(f"/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1010 --offload-arch=gfx1201 --offload-arch=gfx1036 -o {W}/probe {W}/probe.cpp 2>&1 | tail -1")
hb("build rocalution simple-spmv")
rc,o=run(f"/opt/rocm/bin/hipcc -O2 -std=c++17 --offload-arch=gfx1010 --offload-arch=gfx1201 --offload-arch=gfx1036 -I/opt/rocm/include -o {W}/spmv ~/src/rocm-libraries/projects/rocalution/clients/samples/simple-spmv.cpp -L/opt/rocm/lib -lrocalution -lrocalution_hip > {W}/spmv-compile.log 2>&1; echo RC=$?; grep -E 'error:' {W}/spmv-compile.log | head -4; ls -la {W}/spmv 2>&1|head -1", timeout=1500)
out("SPMVCOMPILE "+o[-900:])
hb("build hipsparselt sample")
rc,o=run(f"/opt/rocm/bin/hipcc -O2 -std=c++17 --offload-arch=gfx1010 --offload-arch=gfx1201 --offload-arch=gfx1036 -I/opt/rocm/include -o {W}/spmm ~/src/rocm-libraries/projects/hipsparselt/clients/samples/example_spmm_strided_batched.cpp -L/opt/rocm/lib -lhipsparselt > {W}/spmm-compile.log 2>&1; echo RC=$?; grep -E 'error:' {W}/spmm-compile.log | head -4; ls -la {W}/spmm 2>&1|head -1", timeout=1500)
out("SPMMCOMPILE "+o[-900:])
CHIPS=[("1","gfx1010",{}),("0","gfx1201",{"TENSILE_AUTO_GSU_ALGO":"1"}),("2","gfx1036",{"HSA_OVERRIDE_GFX_VERSION":"10.3.6"})]
for name in ["spmv","spmm"]:
    for vis,arch,extra in CHIPS:
        env={"HIP_VISIBLE_DEVICES":vis}; env.update(extra)
        rc,o=run(f"{W}/probe", timeout=60, env=env); out(f"PROBE {name} {arch}: {o.strip()[-140:]}")
        hb(f"run {name} {arch}")
        rc,o=run(f"timeout 240 {W}/{name} 2>&1 | tail -10; echo RUN_RC=${{PIPESTATUS[0]}}", timeout=300, env=env)
        out(f"RUN {name} {arch}: {o.strip()[-1300:]}")
out("[done] remainder4")
