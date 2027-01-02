
import json
P="~/joe-link/opt-hipdnn-phases.json"
d=json.load(open(P))
upd={2: ('done', "DONE — both chips: dlopen libhipdnn_backend.so OK, hipdnnCreate st=0, hipdnnDestroy st=0, card name-asserted (dev0 'AMD Radeon RX 9070 XT' gfx1201; dev1 'AMD Radeon RX 5700 XT' gfx1010:xnack-, power/control=on verified on 0000:07:00.0/.1 first) — job opt-remain-hipdnn-11-probe."), 3: ('running', 'Building the in-tree example_engine_plugin (naive HIP ConvForward kernel) against the side install, then running its conv sample per chip vs CPU FP64.')}
for idx,(st,note) in upd.items():
    d["items"][int(idx)]["state"]=st
    if note is not None: d["items"][int(idx)]["note"]=note
d["updated"]='2026-12-14T14:40:00'
open(P,"w").write(json.dumps(d,ensure_ascii=False)+"\n")
print("FLIPPED", [(d["items"][int(i)]["name"][:40], d["items"][int(i)]["state"]) for i in upd])
print("[done] flip")
import time; time.sleep(15)
