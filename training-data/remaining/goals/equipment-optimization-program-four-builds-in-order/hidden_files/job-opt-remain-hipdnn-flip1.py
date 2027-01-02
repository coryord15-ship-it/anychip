
import json
P="~/joe-link/opt-hipdnn-phases.json"
d=json.load(open(P))
upd={0: ('running', 'Recon running (job opt-remain-hipdnn-01-recon).')}
for idx,(st,note) in upd.items():
    d["items"][int(idx)]["state"]=st
    if note is not None: d["items"][int(idx)]["note"]=note
d["updated"]='2026-12-14T14:22:00'
open(P,"w").write(json.dumps(d,ensure_ascii=False)+"\n")
print("FLIPPED", [(d["items"][int(i)]["name"][:40], d["items"][int(i)]["state"]) for i in upd])
print("[done] flip")
import time; time.sleep(15)
