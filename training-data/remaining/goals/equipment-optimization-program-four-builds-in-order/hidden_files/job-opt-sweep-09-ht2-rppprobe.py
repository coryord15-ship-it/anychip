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
rc,o=run("find ~/src/rocm-libraries/projects/hiptensor -name 'data_types.hpp' -o -name 'utils.hpp' | head; nm -D /opt/rocm/lib/librpp.so 2>/dev/null | grep -i 'rppCreate\\|rppt_brightness' | head; grep -n 'typedef struct RpptDesc' -A 25 /opt/rocm/include/rpp/rppdefs.h | head -40; grep -n 'RppStatus rppCreateWithStreamAndBatchSize\\|rppCreateWithStreamAndBatchSize(' /opt/rocm/include/rpp/*.h | head -4; grep -n 'rppt_init_tensor_descriptor\\|RppStatus rppt' /opt/rocm/include/rpp/rppt.h | head")
out("PROBES "+o[:4000])
S="$HOME/src/rocm-libraries/projects/hiptensor/samples/01_contraction/simple_bilinear_contraction_f32_f32_f32_f32_compute_f32.cpp"
hb("ht compile retry")
rc,o=run(f"INC=''; for d in $(find $HOME/src/rocm-libraries/projects/hiptensor -name data_types.hpp -o -name utils.hpp | xargs -n1 dirname | sort -u); do INC=\"$INC -I$d\"; done; echo INCDIRS $INC; /opt/rocm/bin/hipcc -O2 -std=c++17 --offload-arch=gfx1010 --offload-arch=gfx1201 --offload-arch=gfx1036 -I/opt/rocm/include -I$HOME/src/rocm-libraries/projects/hiptensor/samples $INC -o {W}/ht {S} -L/opt/rocm/lib -lhiptensor > {W}/ht-compile2.log 2>&1; echo RC=$?; grep -E 'error:' {W}/ht-compile2.log | head -5; ls -la {W}/ht 2>&1 | head -1", timeout=1500)
out("HTCOMPILE2 "+o[-1500:])
CHIPS=[("1","gfx1010",{}),("0","gfx1201",{"TENSILE_AUTO_GSU_ALGO":"1"}),("2","gfx1036",{"HSA_OVERRIDE_GFX_VERSION":"10.3.6"})]
for vis,arch,extra in CHIPS:
    env={"HIP_VISIBLE_DEVICES":vis}; env.update(extra)
    rc,o=run(f"{W}/probe", timeout=60, env=env); out(f"PROBE {arch}: {o.strip()[-160:]}")
    hb(f"run ht {arch}")
    rc,o=run(f"timeout 300 {W}/ht 2>&1 | tail -12; echo RUN_RC=${{PIPESTATUS[0]}}", timeout=360, env=env)
    out(f"RUN ht {arch}: {o.strip()[-1400:]}")
out("[done] sweep-ht2")
