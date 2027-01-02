
import json
P="~/joe-link/opt-fsr-phases.json"
d=json.load(open(P))
upd={2: ('done', "MEASURED Dec 15: stock SDK 2.4.0 provider on gfx1010 offers ONLY FSR 3.1.6 + 2.3.4 (GetVersions verbatim); control on the 9070 XT offers 4.1.2 and runs it — the wall is a hardware filter inside AMD's own DLL. FSR 3.1.6 baseline PASS on the 5700 (the trap config). Proof vehicle was a Wine/GE-Proton ffx-api host (no Linux .so provider exists). Full record: record-fsr-5700xt.md."), 3: ('done', 'EXHAUSTED IN LINUX Dec 15: OptiScaler engages only via dxgi.dll proxy preload; hooks patch FSR4 model selection + support checks; force=3 (INT8 Lite) reports INT8 Lite: true on gfx1010. BUT default VulkanUpscaler silently substituted FSR 2.2 (log-caught); VKon12 route blocked under Wine (LoadVulkanExternalMemoryFunctions failed — no VK_KHR_external_semaphore_fd/fence_fd in winevulkan); native fsr31 route DEADLOCKS in inner context creation (22.5 min watch, GPU 0 percent throughout). Windows finish removes both blockers.'), 4: ('done', 'VERDICT: PARTIAL — wall standing in Linux, measured end to end. Record written: record-fsr-5700xt.md (what ran, card name-asserts, verbatim walls, network watch clean — zero non-loopback connections in any run). Windows finish (First Descendant, separate go) needs: native OptiScaler injection, Fsr4Update=true + Fsr4ForceEnableInt8=3 + watermark, proof by watermark text or log feature lines — never the 4.1.2 label alone (it fronted for FSR 2.2 here).')}
for idx,(st,note) in upd.items():
    d["items"][int(idx)]["state"]=st
    if note is not None: d["items"][int(idx)]["note"]=note
d["updated"]='2026-12-16T04:28:00'
open(P,"w").write(json.dumps(d,ensure_ascii=False)+"\n")
print("FLIPPED", [(d["items"][int(i)]["name"][:40], d["items"][int(i)]["state"]) for i in upd])
print("[done] flip")
import time; time.sleep(15)
