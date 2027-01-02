import json, datetime, time
P="~/joe-link/opt-pullback-phases.json"
d=json.load(open(P))
d["headline"]="DONE \u2014 BLENDER ON 5700 XT CANARY (Cory's go, Dec 15, 2026, 11:37 PM): Eevee route YES, Cycles route NO. Eevee pinned to the 5700 XT with DRI_PRIME=pci-0000_07_00_0 rendered for real (card VRAM +168 MB during passes, 9070 XT stayed at desktop baseline) \u2014 the 5700 XT can be Blender's dedicated card for Eevee/Workbench work while Q-tip owns the 9070. Cycles cannot: Blender 4.0.2 under ROCm 7.2.4 enumerates ZERO HIP GPU devices (the 9070 is invisible too), so Cycles falls back to CPU. Full record: record-blender-5700xt-canary.md. (Tab slot reused from finished PULLBACK, phases backed up on the box; Pullback record: record-pullback-scene.md.)"
d["items"][1]["state"]="done"
d["items"][1]["note"]="FAIL for the pin: HIP enumeration lists only the CPU \u2014 zero GPU devices on ROCm 7.2.4 (9070 XT equally invisible; not a gfx1010-only refusal). Render silently fell back to CPU (real frame, visually checked); Blender segfaulted on exit after writing outputs (rc -11, both runs). Nothing to enable = nothing to pin."
d["items"][2]["state"]="done"
d["items"][2]["note"]="PASS via OpenGL + DRI_PRIME=pci-0000_07_00_0: 8 Eevee passes at 640x480; sysfs VRAM on card2 (5700 XT) peaked 179.7 MB vs 11.7 MB baseline while card1 (9070 XT) stayed at desktop baseline. Vulkan route dead in this build: --gpu-backend accepts only [opengl] (verbatim), so MESA_VK_DEVICE_SELECT cannot pin Eevee in Blender 4.0.2. Frame visually checked."
d["items"][3]["state"]="done"
d["items"][3]["note"]="DONE Dec 16: both frames pulled off the box and visually verified (real shaded cube, not blank). Verdict + full evidence in record-blender-5700xt-canary.md. Bottom line: YES for Eevee/Workbench via DRI_PRIME; NO for Cycles on this stack."
d["updated"]=datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
open(P,"w",encoding="utf-8").write(json.dumps(d, ensure_ascii=False)+"\n")
print("FINAL_PHASES_WRITTEN", flush=True)
print("[done] blender5700-verdicttab", flush=True)
time.sleep(5)
