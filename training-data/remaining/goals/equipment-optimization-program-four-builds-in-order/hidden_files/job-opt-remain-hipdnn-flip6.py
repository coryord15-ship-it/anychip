
import json
P="~/joe-link/opt-hipdnn-phases.json"
d=json.load(open(P))
upd={5: ('done', 'DONE — record-hipdnn.md written. gfx1201: built+loads+correct (rel 5.215406e-07). gfx1010: built+loads+correct (rel 5.215406e-07). Install: ~/hipdnn-gfx1201-1010-install (29 MB). Stock /opt/rocm tree hash bac873ad… identical before/after/at close; source tree pristine @ a834f960; no gfx1036 anywhere.')}
for idx,(st,note) in upd.items():
    d["items"][int(idx)]["state"]=st
    if note is not None: d["items"][int(idx)]["note"]=note
d["updated"]='2026-12-14T14:50:00'
open(P,"w").write(json.dumps(d,ensure_ascii=False)+"\n")
print("FLIPPED", [(d["items"][int(i)]["name"][:40], d["items"][int(i)]["state"]) for i in upd])
print("[done] flip")
import time; time.sleep(15)
