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
rc,o=run("ls ~/src/rocm-libraries/projects/hiptensor/ 2>/dev/null; ls ~/src/rocm-libraries/projects/hiptensor/examples/ 2>/dev/null | head; grep -n 'hiptensorCreateContractionDescriptor\\|hiptensorCreatePlan\\|hiptensorExecutePlan\\|hiptensorContractionPlanExecute\\|hiptensorCreateContractionPlan' /opt/rocm/include/hiptensor/hiptensor.h | head -12; echo ---RPP---; grep -n 'rppCreateWith\\|rppt_brightness_gpu\\|RppStatus rppCreate' /opt/rocm/include/rpp/rpp.h /opt/rocm/include/rpp/rppt.h 2>/dev/null | head -12; grep -rn 'rppCreateWithStreamAndBatchSize\\|rppCreateWithBatchSize' /opt/rocm/include/rpp/*.h | head -5")
out("APIPROBE "+o[:3500])
# ---- hipTensor via upstream example if present ----
rc,o=run("find ~/src/rocm-libraries/projects/hiptensor -name '*.cpp' -path '*example*' 2>/dev/null | head; find ~/src/rocm-libraries/projects/hiptensor -name '*.cpp' 2>/dev/null | head -8; ls /opt/rocm/share 2>/dev/null | head")
out("HTSRC "+o[:2000])
out("[done] sweep-tensor-rpp-probe")
