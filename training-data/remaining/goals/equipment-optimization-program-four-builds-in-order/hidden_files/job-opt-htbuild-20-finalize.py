#!/usr/bin/env python3
import os, subprocess, json
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(s): print(f"[hb] {s}", flush=True)
def run(cmd, timeout=300):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash")
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -9, f"ERR {ex}"
hb("stock libhiptensor hash vs baseline")
rc,o=run("sha256sum /opt/rocm/lib/libhiptensor.so* 2>/dev/null | head -4; echo BASELINE:; cat ~/htbuild-stock-sha.txt 2>/dev/null")
out(o[-1200:])
hb("source tree pristine?")
rc,o=run("cd ~/src/rocm-libraries && git status --porcelain -- projects/hiptensor | head -5; git rev-parse HEAD")
out(o[-600:])
hb("side prefix contents")
rc,o=run("du -sh ~/hiptensor-gfx1201-1036-install; ls ~/hiptensor-gfx1201-1036-install/lib | head -8")
out(o[-800:])
hb("flip box phases: grade failed at plan stage, verdict done")
BOX="~/joe-link/opt-hiptensor-phases.json"
try:
    d=json.load(open(BOX))
    items=d if isinstance(d,list) else d.get("items") or d.get("phases") or []
    def find(name):
        for it in items:
            if name.lower() in str(it.get("name","")).lower() or name.lower() in str(it.get("id","")).lower(): return it
        return None
    g=find("grade gfx1201") or find("grade-gfx1201")
    if g is not None:
        g["state"]="failed"
        g["note"]=("FAIL at plan stage: descriptors + CreateContraction OK for FP16/BF16 compute (st=0), "
                   "but hiptensorCreatePlan = 13 EXECUTION_FAILED for every algo variant (DEFAULT/ACTOR_CRITIC/DEFAULT_PATIENT, JIT on/off, ws 0 and 256MB). "
                   "FP32 compute rejected earlier at CreateContraction = 8 ARCH_MISMATCH (matrixCoreSupport admits gfx1201 only for 16F/16BF). "
                   "No contraction ever executed - no grade error numbers exist.")
    v=find("verdict")
    if v is not None:
        v["state"]="done"
        v["note"]=("gfx1201: BUILT + INSTALLED + LOADS (dlopen OK, hiptensorCreate=0; stock load-guard does not fire) "
                   "but CANNOT COMPUTE: plan creation fails (st=13) - the build's CK contraction instances are XDL/MFMA-class; "
                   "none admits gfx1201. Grade FAIL at plan stage. gfx1036: code built+installed in the two-target build; "
                   "grade not run - Cory's call, Dec 14. Stock /opt/rocm untouched (hash verified).")
    json.dump(d, open(BOX,"w"), indent=1)
    out("BOX_PHASES_UPDATED")
    out(json.dumps(items, indent=1)[-2500:])
except Exception as ex:
    out(f"PHASE_ERR {ex}")
out("[done] htbuild-finalize")
