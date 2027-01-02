#!/usr/bin/env python3
import json, time
p="~/joe-link/opt-hollow-phases.json"
d=json.load(open(p))
print("ITEMS_BEFORE")
for i,it in enumerate(d["items"]):
    print(i, "|", it.get("state"), "|", str(it.get("title",""))[:80], "|", str(it.get("note",""))[:200])
NEW_BUILD="rocRAND PERSONAL PATCH Dec 14: rebuilt from ~/src/rocm-libraries @ a834f960 with GPU_TARGETS gfx1010;gfx1201 (the stubtest cure pairing, not the failed gfx1010;gfx1030) into sibling side prefix ~/rocrand-gfx1010-1201-install (129M, librocrand.so.1.1 130,320,736 B; roc-obj-ls 60 gfx1010 + 15 gfx1201 bundles). Stock /opt/rocm untouched."
NEW_GRADE="rocRAND grade PASS on 5700 XT (name-asserted gfx1010): CREATE/SEED/UNIFORM/NORMAL all st=0, RUN_RC=0 - generate no longer segfaults. Uniform n=1048576 mean=0.50033 var=0.08345 (target 0.08333) max=0.999997 KS=0.00107 lag1=0.00063; Normal mean=0.00078 var=1.00211 KS_sub=0.00130 lag1=0.00001. Matches Lane 2 healthy stock-on-9070 distributional grade (KS 0.00107/0.00108). VERDICT: built+correct."
changed=[]
for i,it in enumerate(d["items"]):
    blob=(str(it.get("title",""))+" "+str(it.get("note",""))).lower()
    if "rocrand" in blob and "built+broken" in blob:
        it["note"]=it["note"].replace("rocRAND built+broken","rocRAND built+correct (Dec 14 patch: gfx1010;gfx1201 rebuild, grade PASS - see record addendum)")
        it["note"]=it["note"].replace("rocRAND: built+broken","rocRAND: built+correct")
        changed.append((i,"catalog"))
    elif "rocrand" in blob and ("grade" in blob or "generat" in blob):
        it["state"]="done"; it["note"]=NEW_GRADE; changed.append((i,"grade"))
    elif "rocrand" in blob and ("build" in blob or "built" in blob):
        it["state"]="done"; it["note"]=NEW_BUILD; changed.append((i,"build"))
print("CHANGED", changed)
d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S")
json.dump(d, open(p,"w"), indent=1)
d2=json.load(open(p))
print("ITEMS_AFTER")
for i,it in enumerate(d2["items"]):
    print(i, "|", it.get("state"), "|", str(it.get("title",""))[:80], "|", str(it.get("note",""))[:220])
print("[done] opt-rocrand-flip")
