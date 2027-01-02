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
PH="~/joe-link/opt-hiptensor-phases.json"
def phase_update(fn):
    try:
        d=json.load(open(PH)); fn(d); json.dump(d, open(PH,"w"), indent=1)
    except Exception as ex: out(f"PHASE_UPDATE_ERR {ex}")
def set_item(d, prefix, state=None, note=None):
    for it in d["items"]:
        if it["name"].startswith(prefix):
            if state: it["state"]=state
            if note is not None: it["note"]=note
hb("box phases: iGPU grade skipped per Cory ruling; gfx1201 grade running")
phase_update(lambda d: (set_item(d,"Grade gfx1036","skipped","not run — Cory's call, Dec 14"),
                        set_item(d,"Grade gfx1201","running"),
                        set_item(d,"Load probe per chip","done","gfx1201 (RX 9070 XT, name-asserted): side lib DLOPEN OK, hiptensorCreate st=0, destroy st=0 — stock load-guard exit does NOT fire on the from-source build. gfx1036 leg dropped by Cory's ruling Dec 14 (grade not run); series verdict is gfx1201 only (job opt-htbuild-04b-probe)")))
INC="~/hiptensor-gfx1201-1036-install/include/hiptensor"
hb("contraction API signatures in installed headers")
rc,o=run(f"grep -n 'hiptensorCreate\\|hiptensorContract\\|hiptensorInit' {INC}/hiptensor.h | head -40")
out(o[-3000:])
hb("descriptor/plan API")
rc,o=run(f"grep -n 'Descriptor\\|PlanPreference\\|CreatePlan\\|EstimateWorkspace' {INC}/hiptensor.h | head -30")
out(o[-2500:])
hb("enums: data types / op types / compute / algo")
rc,o=run(f"grep -n 'HIPTENSOR_R_16F\\|HIPTENSOR_R_16BF\\|HIPTENSOR_R_32F\\|HIPTENSOR_COMPUTE\\|HIPTENSOR_OP_IDENTITY\\|HIPTENSOR_ALGO' {INC}/hiptensor_types.h | head -40")
out(o[-2500:])
hb("status enum values (for st=8 reading)")
rc,o=run(f"grep -n 'HIPTENSOR_STATUS' {INC}/hiptensor_types.h | head -20")
out(o[-1500:])
out("[done] htbuild-apirecon")
