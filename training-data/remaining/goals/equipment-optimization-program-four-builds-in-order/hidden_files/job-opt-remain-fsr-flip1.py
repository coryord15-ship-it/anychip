
import json
P="~/joe-link/opt-fsr-phases.json"
d=json.load(open(P))
upd={0: ('done', 'Recon done Dec 15: FidelityFX SDK ABSENT, OptiScaler ABSENT, Steam/Proton/Wine ABSENT on the Linux box. Vulkan RADV Mesa 25.2.8 / API 1.4.318; devices 9070 XT (0x7550), 5700 XT (0x731f NAVI10), iGPU (excluded). 5700 XT power/control=on already, both functions (07:00.0 + audio 07:00.1). Toolchain complete (cmake 3.28, ninja, ROCm clang 22, glslc). No KFD PIDs — Q-tip down.'), 1: ('running', 'Acquiring FidelityFX SDK + OptiScaler 0.9.5 via detached transfers.')}
for idx,(st,note) in upd.items():
    d["items"][int(idx)]["state"]=st
    if note is not None: d["items"][int(idx)]["note"]=note
d["updated"]='2026-12-16T02:46:34'
open(P,"w").write(json.dumps(d,ensure_ascii=False)+"\n")
print("FLIPPED", [(d["items"][int(i)]["name"][:40], d["items"][int(i)]["state"]) for i in upd])
print("[done] flip")
import time; time.sleep(15)
