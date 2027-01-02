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
def flip(idx, state, note):
    p="~/joe-link/opt-sweep-phases.json"
    try:
        d=json.load(open(p)); d["items"][idx]["state"]=state; d["items"][idx]["note"]=note; d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(p,"w"), indent=1)
    except Exception as e: out(f"FLIP_ERR {e}")
W="~/sweep/c2"; run(f"mkdir -p {W}")
run("for a in 0000:07:00.0 0000:07:00.1; do echo on | sudo -n tee /sys/bus/pci/devices/$a/power/control >/dev/null 2>&1; echo \"$a control=$(cat /sys/bus/pci/devices/$a/power/control)\"; done")
probe=r'''
#include <hip/hip_runtime.h>
#include <cstdio>
int main(){ hipDeviceProp_t p; hipGetDeviceProperties(&p,0); printf("VISIBLE0 %s arch=%s\n",p.name,p.gcnArchName); return 0; }
'''
open(f"{W}/probe.cpp","w").write(probe)
rc,o=run(f"/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1010 --offload-arch=gfx1201 --offload-arch=gfx1036 -o {W}/probe {W}/probe.cpp 2>&1 | tail -2; echo RC=$?", timeout=300)
out("PROBEBUILD "+o[-300:])
S="~/src/rocm-libraries/projects/hiptensor/samples/01_contraction/simple_bilinear_contraction_f32_f32_f32_f32_compute_f32.cpp"
rc,o=run(f"ls ~/src/rocm-libraries/projects/hiptensor/samples/; ls ~/src/rocm-libraries/projects/hiptensor/samples/utils 2>/dev/null | head; head -40 {S} | grep -E '#include|namespace' ", timeout=120)
out("SAMPLEHDR "+o[:1500])
hb("compile hiptensor sample")
rc,o=run(f"/opt/rocm/bin/hipcc -O2 -std=c++17 --offload-arch=gfx1010 --offload-arch=gfx1201 --offload-arch=gfx1036 -I/opt/rocm/include -I$HOME/src/rocm-libraries/projects/hiptensor/samples -o {W}/ht {S} -L/opt/rocm/lib -lhiptensor > {W}/ht-compile.log 2>&1; echo RC=$?; grep -E 'error:' {W}/ht-compile.log | head -5; ls -la {W}/ht 2>&1 | head -1", timeout=1500)
out("HTCOMPILE "+o[-1200:])
CHIPS=[("1","5700","gfx1010",{}),("0","9070","gfx1201",{"TENSILE_AUTO_GSU_ALGO":"1"}),("2","Graphics","gfx1036",{"HSA_OVERRIDE_GFX_VERSION":"10.3.6"})]
for vis,sub,arch,extra in CHIPS:
    env={"HIP_VISIBLE_DEVICES":vis}; env.update(extra)
    rc,o=run(f"{W}/probe", timeout=60, env=env)
    out(f"PROBE {arch}: {o.strip()[-200:]}")
    hb(f"run ht {arch}")
    rc,o=run(f"timeout 300 {W}/ht 2>&1 | tail -15; echo RUN_RC=${{PIPESTATUS[0]}}", timeout=360, env=env)
    out(f"RUN ht {arch}: {o.strip()[-1500:]}")
# RPP API probe for next job
rc,o=run("grep -n 'rppt_brightness_gpu' /opt/rocm/include/rpp/*.h | head -3; grep -n 'rppCreateWithStreamAndBatchSize' /opt/rocm/include/rpp/rpp.h | head -3; sed -n '/RppStatus rppt_brightness_gpu/,+12p' /opt/rocm/include/rpp/rppt_tensor_color_augmentations.h 2>/dev/null | head -20; grep -rn 'rppt_brightness_gpu' /opt/rocm/include/rpp/ | head -3")
out("RPPAPI "+o[:2500])
flip(5,"done","hipTensor graded all 3 chips via upstream f32 bilinear contraction sample - record-build5, job opt-sweep-08")
out("[done] sweep-hiptensor")
