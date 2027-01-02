import subprocess, os, re, threading, time, json, datetime, sys
SCR="~/blender-5700-canary"; BL="~/blender-4.0.2-linux-x64/blender"
os.makedirs(SCR, exist_ok=True)
class Tee:
    def __init__(self, *streams): self.streams = streams
    def write(self, s):
        for st in self.streams:
            try: st.write(s)
            except Exception: pass
        return len(s)
    def flush(self):
        for st in self.streams:
            try: st.flush()
            except Exception: pass
sys.stdout = Tee(sys.__stdout__, open(SCR+"/cycles_job.log", "w"))
PIN=f'''
import bpy, time, traceback
print("BLENDER_VERSION", bpy.app.version_string, flush=True)
try:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "HIP"
    got = None
    for m in ("get_devices", "refresh_devices"):
        if hasattr(prefs, m):
            getattr(prefs, m)(); got = m; break
    print("DEVICE_REFRESH_VIA", got, flush=True)
    devs = list(prefs.devices)
    print("DEVICES_ENUMERATED", len(devs), flush=True)
    for d in devs:
        print("DEVICE:", repr(d.name), "type=", d.type, "use=", d.use, flush=True)
    matched = 0
    for d in devs:
        want = "5700" in d.name
        d.use = want
        if want: matched += 1
    print("MATCHED_5700_COUNT", matched, flush=True)
    for d in devs:
        print("DEVICE_AFTER:", repr(d.name), "type=", d.type, "use=", d.use, flush=True)
    if matched == 0:
        print("VERDICT_NO_5700_DEVICE_IN_HIP_LIST", flush=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = False
    scene.render.resolution_x = 320
    scene.render.resolution_y = 240
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = "{SCR}/cycles_5700.png"
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    print("RENDER_OK_SECONDS", round(time.time()-t0, 2), flush=True)
    try:
        img = bpy.data.images.get("Render Result")
        if img is not None:
            img.file_format = "JPEG"
            img.save_render("{SCR}/cycles_5700_small.jpg", scene=scene)
            print("SMALL_JPG_SAVED", flush=True)
    except Exception as e:
        print("SMALL_JPG_FAILED", repr(e), flush=True)
except Exception:
    print("CYCLES_TEST_EXCEPTION", flush=True)
    traceback.print_exc()
print("PIN_SCRIPT_END", flush=True)
'''
open(SCR+"/cycles_pin.py","w").write(PIN)
maxvram={}
stop=threading.Event()
def sampler():
    while not stop.is_set():
        try:
            r=subprocess.run(["/opt/rocm/bin/rocm-smi","--showmeminfo","vram"],capture_output=True,text=True,timeout=20)
            for m in re.finditer(r"GPU\[(\d+)\].*?VRAM Total Used Memory \(B\):\s*(\d+)", r.stdout, re.S):
                g=int(m.group(1)); v=int(m.group(2))
                if v>maxvram.get(g,0): maxvram[g]=v
        except Exception:
            pass
        stop.wait(2)
th=threading.Thread(target=sampler,daemon=True); th.start()
print("POWER_CONTROL_NOW", subprocess.run("cat /sys/bus/pci/devices/0000:07:00.0/power/control /sys/bus/pci/devices/0000:07:00.1/power/control",shell=True,capture_output=True,text=True).stdout.strip().replace("\n","/"), flush=True)
t0=time.time()
try:
    r=subprocess.run([BL,"-b","--factory-startup","-noaudio","--python",SCR+"/cycles_pin.py"],
                     capture_output=True,text=True,timeout=1800)
    out=r.stdout+r.stderr; rc=r.returncode
except subprocess.TimeoutExpired:
    out="BLENDER_TIMEOUT_1800s"; rc=-99
dur=round(time.time()-t0,1)
stop.set(); th.join(timeout=5)
open(SCR+"/cycles_blender.log","w").write(out)
print("BLENDER_RC", rc, "WALL_SECONDS", dur, flush=True)
keep=[l for l in out.splitlines() if re.search(r"DEVICE|VERDICT|RENDER_OK|EXCEPTION|Error|error|Failed|failed|HIP|kernel|Device|Saved:|Time:|PIN_SCRIPT_END|BLENDER_VERSION|MATCHED", l)]
print("--- BLENDER KEY LINES (last 45) ---", flush=True)
for l in keep[-45:]: print(l[:220], flush=True)
p=SCR+"/cycles_5700.png"
print("PNG:", (os.path.getsize(p) if os.path.exists(p) else "MISSING"), "bytes", flush=True)
j=SCR+"/cycles_5700_small.jpg"
print("JPG:", (os.path.getsize(j) if os.path.exists(j) else "MISSING"), "bytes", flush=True)
print("MAX_VRAM_BYTES_BY_GPU_DURING_RENDER", json.dumps(maxvram), flush=True)
r2=subprocess.run(["/opt/rocm/bin/rocm-smi","--showmeminfo","vram"],capture_output=True,text=True,timeout=30)
print("VRAM_AFTER:", " | ".join(l.strip() for l in r2.stdout.splitlines() if "Used Memory" in l), flush=True)
def upd(note1, note2):
    P="~/joe-link/opt-pullback-phases.json"; d=json.load(open(P))
    d["items"][1]["state"]="done"; d["items"][1]["note"]=note1
    d["items"][2]["state"]="running"; d["items"][2]["note"]=note2
    d["updated"]=datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    open(P,"w",encoding="utf-8").write(json.dumps(d, ensure_ascii=False)+"\n")
    print("PHASES_UPDATED", flush=True)
ok = ("RENDER_OK_SECONDS" in out) and os.path.exists(p)
upd(f"Cycles/HIP run finished: blender rc={rc}, wall {dur}s, PNG {'written' if os.path.exists(p) else 'MISSING'}, max VRAM by GPU during render {json.dumps(maxvram)}. Visual gate + full verdict in the record.",
    "Eevee/Workbench test running.")
print("[done] blender5700-cycles", flush=True)
time.sleep(5)
