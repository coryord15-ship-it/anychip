
import json
P="~/joe-link/opt-rocshmem-phases.json"
d=json.load(open(P))
upd={3: ('done', ' DONE — init/teardown PASS on BOTH cards (rocshmem_init/finalize clean solo and in the 2-PE world, cards name-asserted; 5700 power/control=on verified). Solo self-put: gfx1201 PASS (BAD=0/4096); gfx1010 FAIL (BAD=4096/4096).'), 4: ('running', 'Cross-device PARTIAL: transfers EXECUTED on the 9070 PASS both directions (PUT 0->1 verified on the 5700 BAD=0; GET 0<-1 BAD=0; 16,384 B each). Transfers executed on the 5700 FAIL (PUT 1->0 BAD=4096; GET 1<-0 BAD=4096). IPC heap mapping works both ways; the gfx1010 device-side path does not move data. Working the alternates: fatbin arch check, host-API put/get variant, then Config B (ro_ipc).')}
for idx,(st,note) in upd.items():
    d["items"][int(idx)]["state"]=st
    if note is not None: d["items"][int(idx)]["note"]=note
d["updated"]='2026-12-14T15:15:00'
open(P,"w").write(json.dumps(d,ensure_ascii=False)+"\n")
print("FLIPPED", [(d["items"][int(i)]["name"][:40], d["items"][int(i)]["state"]) for i in upd])
print("[done] flip")
import time; time.sleep(15)
