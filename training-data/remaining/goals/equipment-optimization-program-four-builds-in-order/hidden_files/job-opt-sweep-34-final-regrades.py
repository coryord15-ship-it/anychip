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
def flip(fname, idx, state, note):
    p=f"~/joe-link/{fname}"
    try:
        d=json.load(open(p)); d["items"][idx]["state"]=state; d["items"][idx]["note"]=note; d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(p,"w"), indent=1); out(f"FLIP {fname}[{idx}]={state}")
    except Exception as e: out(f"FLIP_ERR {fname} {idx} {e}")
run("for a in 0000:07:00.0 0000:07:00.1; do echo on | sudo -n tee /sys/bus/pci/devices/$a/power/control >/dev/null 2>&1; echo \"$a control=$(cat /sys/bus/pci/devices/$a/power/control)\"; done")
W="~/sweep/rem2"; C2="~/sweep/c2"
OMP="/opt/rocm/lib/llvm/lib"
for vis,arch,extra in [("1","gfx1010",{}),("2","gfx1036",{"HSA_OVERRIDE_GFX_VERSION":"10.3.6"})]:
    env={"HIP_VISIBLE_DEVICES":vis, "LD_LIBRARY_PATH": f"{OMP}:~/rocalution-sweep-install/lib:~/rocsparse-gfx1010-install/lib:~/rocblas-gfx1010-install/lib:/opt/rocm/lib"}; env.update(extra)
    rc,o=run(f"{W}/probe", timeout=60, env=env); out(f"PROBE spmv-side {arch}: {o.strip()[-140:]}")
    hb(f"regrade spmv {arch}")
    rc,o=run(f"timeout 240 {W}/spmv-side {W}/tri64.mtx 2>&1 | tail -8; echo RUN_RC=${{PIPESTATUS[0]}}", timeout=300, env=env)
    out(f"REGRADE spmv {arch}: {o.strip()[-1300:]}")
# RPP new API with executionBackend arg
rc,o=run(f"sed 's/rppt_brightness_gpu/rppt_brightness/; s/RpptRoiType::XYWH, handle)/RpptRoiType::XYWH, handle, RppBackend::RPP_HIP_BACKEND)/' {C2}/rpp.cpp > {C2}/rpp4.cpp; grep -n 'rppt_brightness' {C2}/rpp4.cpp")
out("RPP4SRC "+o[:300])
ARCH="--offload-arch=gfx1010 --offload-arch=gfx1201 --offload-arch=gfx1036"
rc,o=run(f"/opt/rocm/bin/hipcc -O2 -std=c++17 -DGPU_SUPPORT=1 {ARCH} -I~/rpp-sweep-install/include -I/opt/rocm/include -o {C2}/rpp-side4 {C2}/rpp4.cpp -L~/rpp-sweep-install/lib -lrpp -Wl,-rpath,~/rpp-sweep-install/lib:/opt/rocm/lib > {C2}/rpp-side4.log 2>&1; echo RC=$?; grep -E 'error:' {C2}/rpp-side4.log | head -4; ls -la {C2}/rpp-side4 2>&1|head -1", timeout=900)
out("COMPILE rpp-side4: "+o[-800:])
for sub,arch,env in [("5700","gfx1010",{}),("Graphics","gfx1036",{"HSA_OVERRIDE_GFX_VERSION":"10.3.6"})]:
    rc,o=run(f"timeout 120 {C2}/rpp-side4 '{sub}' '{arch}' 2>&1; echo RUN_RC=$?", timeout=180, env=env)
    out(f"REGRADE rpp4 {arch}: {o.strip()[-700:]}")
out("[done] final-regrades")
