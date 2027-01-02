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
rc,o=run("grep -n 'HIPTENSOR_PLAN_ATTR' /opt/rocm/include/hiptensor/hiptensor_types.h; sed -n '/hiptensorStatus_t hiptensorContract(/,/^$/p' /opt/rocm/include/hiptensor/hiptensor.h | head -14; grep -rn 'rppAcceleratorQueue_t' /opt/rocm/include/rpp/*.h | grep -i 'typedef\\|define' | head -4; grep -n 'RPP_BACKEND_HIP\\|HIP_BACKEND' /opt/rocm/include/rpp/rpp_backend.h | head")
out("API4 "+o[:3000])
# patch ht: execute name + drop PlanGetAttribute workspace (use wsEst only)
run(f"sed -i 's/hiptensorContractionExecute/hiptensorContract/' {W}/ht.cpp; python3 - <<'EOF'\nimport re\ns=open('{W}/ht.cpp').read()\ns=re.sub(r'  uint64_t ws=0;.*?\\n', '  uint64_t ws=wsEst;\\n', s, flags=re.S)\nopen('{W}/ht.cpp','w').write(s)\nprint('patched')\nEOF\ngrep -n 'hiptensorContract\\|uint64_t ws' {W}/ht.cpp")
out("HTPATCH "+o[:800] if False else run(f"grep -n 'hiptensorContract\\|uint64_t ws' {W}/ht.cpp")[1][:800])
# patch rpp: include backend header first
rc,o=run(f"python3 -c \"s=open('{W}/rpp.cpp').read(); s=s.replace('#include <rpp/rpp.h>','#include <rpp/rpp_backend.h>\\n#include <rpp/rpp.h>'); open('{W}/rpp.cpp','w').write(s); print('rpp patched')\"")
out(o[:300])
ARCH="--offload-arch=gfx1010 --offload-arch=gfx1201 --offload-arch=gfx1036"
for name,libs,extra in [("ht","-L/opt/rocm/lib -lhiptensor",""),("rpp","-L/opt/rocm/lib -lrpp","-DGPU_SUPPORT=1")]:
    hb(f"compile {name}")
    rc,o=run(f"/opt/rocm/bin/hipcc -O2 -std=c++17 {extra} {ARCH} -I/opt/rocm/include -o {W}/{name} {W}/{name}.cpp {libs} > {W}/{name}-compile.log 2>&1; echo RC=$?; grep -E 'error:' {W}/{name}-compile.log | head -6; ls -la {W}/{name} 2>&1|head -1", timeout=1200)
    out(f"COMPILE {name}: {o[-1300:]}")
CHIPS=[("5700","gfx1010",{}),("9070","gfx1201",{"TENSILE_AUTO_GSU_ALGO":"1"}),("Graphics","gfx1036",{"HSA_OVERRIDE_GFX_VERSION":"10.3.6"})]
for name in ["ht","rpp"]:
    for sub,arch,env in CHIPS:
        hb(f"run {name} {arch}")
        rc,o=run(f"timeout 180 {W}/{name} '{sub}' '{arch}' 2>&1; echo RUN_RC=$?", timeout=240, env=env)
        out(f"RUN {name} {arch}: {o.strip()[-1000:]}")
out("[done] sweep-tensor-rpp4")
