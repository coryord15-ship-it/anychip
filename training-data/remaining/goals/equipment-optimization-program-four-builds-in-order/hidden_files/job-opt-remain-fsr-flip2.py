
import json
P="~/joe-link/opt-fsr-phases.json"
d=json.load(open(P))
upd={1: ('done', 'Acquired: FidelityFX SDK v2.4.0 cloned (559 MB, ~/src/FidelityFX-SDK); OptiScaler 0.9.5 archive downloaded byte-exact (70,418,897 B) and extraction underway in ~/fsr-work. Nothing was pre-installed on the box.'), 2: ('running', "ROUTE FINDING (Dec 15): native-Linux SDK route BLOCKED at the source — SDK 2.4.0 ships FSR4 ONLY as signed Windows DLLs (amd_fidelityfx_upscaler_vk.dll / dx12.dll); no Linux .so provider exists. Doc gate, super-resolution-ml.md line 347 verbatim: 'FSR4 requires an AMD 7000 series discrete GPU or AMD 9000 series GPU or later.' INT8 models officially target RDNA3 + Ryzen APUs. Proof vehicle = Wine/Proton host running the ffx-api against RADV gfx1010: baseline run with AMD's signed DLL first (refusal, if any, recorded verbatim), then the OptiScaler configuration of the same host.")}
for idx,(st,note) in upd.items():
    d["items"][int(idx)]["state"]=st
    if note is not None: d["items"][int(idx)]["note"]=note
d["updated"]='2026-12-16T02:52:42'
open(P,"w").write(json.dumps(d,ensure_ascii=False)+"\n")
print("FLIPPED", [(d["items"][int(i)]["name"][:40], d["items"][int(i)]["state"]) for i in upd])
print("[done] flip")
import time; time.sleep(15)
