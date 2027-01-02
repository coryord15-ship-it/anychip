
import json
P="~/joe-link/opt-rocshmem-phases.json"
d=json.load(open(P))
upd={4: ('done', " DONE — cross-device communication DEMONSTRATED with an asymmetric RDNA1 wall. 16,384 B per phase, every value verified on the far side. Config A device API: PUT 0->1 PASS (BAD=0), GET 0<-1 PASS (BAD=0); PUT 1->0 FAIL (BAD=4096), GET 1<-0 FAIL (BAD=4096) — transfers EXECUTED on the 9070 move data both ways (incl. into/out of the 5700's heap); transfers executed on the 5700 do not. Host API: PUT both ways PASS, GET 0<-1 PASS, GET 1<-0 FAIL in BOTH configs; Config B device API crashes on the 5700 (illegal memory access). The one cell that never passes anywhere: a GET executed by gfx1010. Full matrix in record-rocshmem.md."), 5: ('done', ' DONE — record-rocshmem.md written: per-card + cross-device verdicts, both configurations + both API surfaces with verbatim failures, deps + apt packages, install prefixes (Config A ~/rocshmem-gfx1201-1010-install 4.6 MB; Config B ~/rocshmem-ro-install), stock hash bac873ad... identical before/after, source clean @ 61f20f34, + the forward section on USB-class multi-PC interconnect requirements grounded in the source.')}
for idx,(st,note) in upd.items():
    d["items"][int(idx)]["state"]=st
    if note is not None: d["items"][int(idx)]["note"]=note
d["updated"]='2026-12-14T15:22:00'
open(P,"w").write(json.dumps(d,ensure_ascii=False)+"\n")
print("FLIPPED", [(d["items"][int(i)]["name"][:40], d["items"][int(i)]["state"]) for i in upd])
print("[done] flip")
import time; time.sleep(15)
