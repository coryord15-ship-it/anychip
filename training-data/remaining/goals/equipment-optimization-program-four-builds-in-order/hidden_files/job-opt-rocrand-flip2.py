#!/usr/bin/env python3
import json, time
p="~/joe-link/opt-hollow-phases.json"
d=json.load(open(p))
assert "segfaults in generate" in d["items"][2]["note"], d["items"][2]["note"][:120]
d["items"][2]["state"]="done"
d["items"][2]["note"]="rocRAND grade PASS on 5700 XT (Dec 14 personal patch, name-asserted gfx1010): CREATE/SEED/UNIFORM/NORMAL all st=0, RUN_RC=0 - generate no longer segfaults against ~/rocrand-gfx1010-1201-install. Uniform n=1048576 mean=0.50033 var=0.08345 (target 0.08333) max=0.999997 KS=0.00107 lag1=0.00063; Normal mean=0.00078 var=1.00211 KS_sub=0.00130 lag1=0.00001 - matches Lane 2 healthy stock-on-9070 distributional grade (KS 0.00107/0.00108). VERDICT: built+correct."
d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S")
json.dump(d, open(p,"w"), indent=1)
d2=json.load(open(p))
for i in (1,2,9):
    print(i, "|", d2["items"][i].get("state"), "|", d2["items"][i].get("note","")[:300])
print("[done] opt-rocrand-flip2")
