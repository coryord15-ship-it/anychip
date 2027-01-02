#!/usr/bin/env python3
import os, json
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
BOX="~/joe-link/opt-hiptensor-phases.json"
d=json.load(open(BOX))
items=d if isinstance(d,list) else d.get("items") or d.get("phases") or []
DIAG_NOTE=("record-hiptensor-diagnosis.md written. gfx1201: buildable-from-source candidate (next: GPU_TARGETS=gfx1201-only side build + dlopen probe + grade; hours-scale, unproven past this header). gfx1036: same candidate, weaker (header pass compiles; CK default targets omit it). gfx1010: blocked-with-reason at the CK layer (no macro branch, no CK target, MFMA/XDL instances on RDNA1); only credible route is a shim over hipBLASLt. Load failure is separate: shipped lib exits inside dlopen from its own initializer on ALL chips, contains zero gfx1010/gfx1036 strings, gfx90a=41")
VERD_NOTE=("record-hiptensor-build.md written. gfx1201: built + installed + loads, CANNOT COMPUTE (plan creation st=13; XDL/MFMA-class CK instances, none admits gfx1201) - grade FAIL at plan stage. gfx1036: code built + installed in the two-target build; grade not run - Cory's call, Dec 14. Stock /opt/rocm untouched (sha256 verified).")
for it in items:
    n=str(it.get("name",""))
    if n.startswith("Per-chip verdicts + recommended fix routes"):
        it["note"]=DIAG_NOTE; it["state"]="done"; out("diag verdict item restored")
    if n.startswith("Verdict per chip written to record-hiptensor-build.md"):
        it["note"]=VERD_NOTE; it["state"]="done"; out("build verdict item set done")
json.dump(d, open(BOX,"w"), indent=1)
out("BOX_PHASES_FIXED")
for it in items: out(f"- [{it.get('state')}] {str(it.get('name',''))[:60]}")
out("[done] htbuild-phasefix")
