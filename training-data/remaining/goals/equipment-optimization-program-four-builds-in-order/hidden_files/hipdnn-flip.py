#!/usr/bin/env python3
# usage: hipdnn-flip.py <flipjobname> <ts> <idx:state:note> [...]
import json, pathlib, sys
base = pathlib.Path(__file__).parent
name, ts, specs = sys.argv[1], sys.argv[2], sys.argv[3:]
updates = {}
for s in specs:
    idx, st, note = s.split(":", 2)
    updates[int(idx)] = (st, note if note != "-" else None)
p = base / "hipdnn-phases.json"; d = json.loads(p.read_text())
for idx, (st, note) in updates.items():
    d["items"][idx]["state"] = st
    if note is not None: d["items"][idx]["note"] = note
d["updated"] = ts; p.write_text(json.dumps(d, ensure_ascii=False) + "\n")
code = f'''
import json
P="~/joe-link/opt-hipdnn-phases.json"
d=json.load(open(P))
upd={updates!r}
for idx,(st,note) in upd.items():
    d["items"][int(idx)]["state"]=st
    if note is not None: d["items"][int(idx)]["note"]=note
d["updated"]={ts!r}
open(P,"w").write(json.dumps(d,ensure_ascii=False)+"\\n")
print("FLIPPED", [(d["items"][int(i)]["name"][:40], d["items"][int(i)]["state"]) for i in upd])
print("[done] flip")
import time; time.sleep(15)
'''
(base / f"job-{name}.py").write_text(code)
print(f"job-{name}.py")
