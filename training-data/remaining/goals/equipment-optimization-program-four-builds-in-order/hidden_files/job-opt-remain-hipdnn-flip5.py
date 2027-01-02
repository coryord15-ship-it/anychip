
import json
P="~/joe-link/opt-hipdnn-phases.json"
d=json.load(open(P))
upd={3: ('done', 'DONE — PASS. Hand-written conv through the public frontend graph API (EXAMPLE_PROVIDER_CONV_FWD_ENGINE, in-tree example plugin, HIPRTC-compiled per chip): 1x1x6x6 fractional input x 3x3 filter -> 4x4, vs CPU FP64: MAX_REL_ERR=5.215406e-07, MAX_ABS_ERR=1.434237e-07 (job opt-remain-hipdnn-19d-grade2). Vendor sample also fully passes on this chip (conv exact {54,63,90,99}, ReLU verified, SAMPLE_RC=0, job opt-remain-hipdnn-18-grade).'), 4: ('done', "DONE — PASS, identical numbers: MAX_REL_ERR=5.215406e-07, MAX_ABS_ERR=1.434237e-07, card name-asserted 'AMD Radeon RX 5700 XT' gfx1010:xnack-, power/control=on first. Vendor sample fully passes on this chip too (SAMPLE_RC=0)."), 5: ('running', 'Verdict record being written to record-hipdnn.md.')}
for idx,(st,note) in upd.items():
    d["items"][int(idx)]["state"]=st
    if note is not None: d["items"][int(idx)]["note"]=note
d["updated"]='2026-12-14T14:48:00'
open(P,"w").write(json.dumps(d,ensure_ascii=False)+"\n")
print("FLIPPED", [(d["items"][int(i)]["name"][:40], d["items"][int(i)]["state"]) for i in upd])
print("[done] flip")
import time; time.sleep(15)
