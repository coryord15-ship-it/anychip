import shutil, os, hashlib, datetime, json, time
JL="~/joe-link"; P=os.path.join(JL,"opt-pullback-phases.json")
ts=datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
old=open(P,"rb").read(); bak=P+".bak-blendercanary-"+ts
shutil.copy2(P,bak)
print("BACKUP", bak, "bytes", len(old), "sha16", hashlib.sha256(old).hexdigest()[:16], flush=True)
PH={
"headline": "BLENDER ON 5700 XT \u2014 CANARY TEST (Cory's go, Dec 15, 2026, 11:37 PM): can Blender be forced onto the RX 5700 XT (gfx1010, 8 GB) so that card is Blender's alone while Q-tip owns the 9070 XT? Two routes: (1) Cycles/HIP with only gfx1010 enabled in Blender's device list; (2) Eevee/Workbench pinned by MESA_VK_DEVICE_SELECT. Proof bar: a real frame that passes the visual gate + rocm-smi VRAM evidence on gfx1010 only. NOTE: this tab reuses the finished PULLBACK tab slot (phases file only, no agent change); Pullback's phases were backed up on the box first and its record lives in record-pullback-scene.md. Record: record-blender-5700xt-canary.md.",
"items":[
 {"name":"Tab live (canary phases in the finished PULLBACK slot, Pullback phases backed up first) + recon: PCI/Vulkan IDs read from the box, 5700 power/control=on both functions, tarball Blender 4.0.2 verified","note":"Tab live first, per the gate. Recon running.","state":"running"},
 {"name":"Cycles/HIP route: enumerate Cycles devices in Blender Python, enable ONLY gfx1010 (9070 XT + CPU off), render the tiny scene; frame + device log + VRAM evidence","note":"Not started.","state":"pending"},
 {"name":"Eevee/Workbench route: MESA_VK_DEVICE_SELECT pin to the 5700 XT (IDs read from the box), render the same tiny scene; frame + VRAM evidence","note":"Not started.","state":"pending"},
 {"name":"Visual gate on both frames (actually look at them) + per-engine verdict + record record-blender-5700xt-canary.md","note":"Not started.","state":"pending"}],
"updated":datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")}
open(P,"w",encoding="utf-8").write(json.dumps(PH, ensure_ascii=False)+"\n")
new=open(P,"rb").read()
print("WROTE", P, "bytes", len(new), "sha16", hashlib.sha256(new).hexdigest()[:16], flush=True)
print("[done] blender5700-tab", flush=True)
time.sleep(5)
