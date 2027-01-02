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
sys.stdout = Tee(sys.__stdout__, open(SCR+"/eevee_job.log", "w"))
def run(c,t=90,env=None):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t,executable="/bin/bash",env=env)
        return (r.stdout+r.stderr).strip()
    except subprocess.TimeoutExpired:
        return f"TIMEOUT {c[:60]}"
PIN=f'''
import bpy, time, traceback
print("BLENDER_VERSION", bpy.app.version_string, flush=True)
scene = bpy.context.scene
used = None
for eng in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT", "BLENDER_WORKBENCH"):
    try:
        scene.render.engine = eng
        used = eng
        break
    except Exception as e:
        print("ENGINE_REJECTED", eng, repr(e), flush=True)
print("ENGINE_USED", used, flush=True)
try:
    if used and "EEVEE" in used:
        scene.eevee.taa_render_samples = 16
    scene.render.resolution_x = 320
    scene.render.resolution_y = 240
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = "{SCR}/eevee_5700.png"
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    print("RENDER_OK_SECONDS", round(time.time()-t0, 2), flush=True)
except Exception:
    print("EEVEE_TEST_EXCEPTION", flush=True)
    traceback.print_exc()
print("PIN_SCRIPT_END", flush=True)
'''
open(SCR+"/eevee_pin.py","w").write(PIN)
print("POWER_SET:", run("for f in /sys/bus/pci/devices/0000:07:00.0/power/control /sys/bus/pci/devices/0000:07:00.1/power/control; do echo on | sudo -n tee $f >/dev/null; echo $f=$(cat $f); done"), flush=True)
env=dict(os.environ); env["MESA_VK_DEVICE_SELECT"]="1002:731f"
print("VK_PIN_CHECK (MESA_VK_DEVICE_SELECT=1002:731f):", flush=True)
print(run("timeout 60 vulkaninfo --summary 2>/dev/null | grep -E 'deviceName|vendorID|deviceID|driverName'", env=env), flush=True)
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
t0=time.time()
try:
    r=subprocess.run([BL,"-b","--factory-startup","-noaudio","--python",SCR+"/eevee_pin.py"],
                     capture_output=True,text=True,timeout=900,env=env)
    out=r.stdout+r.stderr; rc=r.returncode
except subprocess.TimeoutExpired:
    out="BLENDER_TIMEOUT_900s"; rc=-99
dur=round(time.time()-t0,1)
stop.set(); th.join(timeout=5)
open(SCR+"/eevee_blender.log","w").write(out)
print("BLENDER_RC", rc, "WALL_SECONDS", dur, flush=True)
keep=[l for l in out.splitlines() if re.search(r"BLENDER_VERSION|ENGINE|RENDER_OK|EXCEPTION|Error|error|Failed|Saved:|PIN_SCRIPT_END|Vulkan|vulkan|GPU|device", l)]
print("--- BLENDER KEY LINES (last 30) ---", flush=True)
for l in keep[-30:]: print(l[:220], flush=True)
p=SCR+"/eevee_5700.png"
print("PNG:", (os.path.getsize(p) if os.path.exists(p) else "MISSING"), "bytes", flush=True)
if os.path.exists(p):
    try:
        from PIL import Image
        im=Image.open(p); im.convert("RGB").save(SCR+"/eevee_5700_small.jpg", quality=82)
        print("SMALL_JPG:", os.path.getsize(SCR+"/eevee_5700_small.jpg"), "bytes", flush=True)
    except Exception as e:
        print("SMALL_JPG_FAILED", repr(e), flush=True)
print("MAX_VRAM_BYTES_BY_GPU_DURING_RENDER", json.dumps(maxvram), flush=True)
r2=subprocess.run(["/opt/rocm/bin/rocm-smi","--showmeminfo","vram"],capture_output=True,text=True,timeout=30)
print("VRAM_AFTER:", " | ".join(l.strip() for l in r2.stdout.splitlines() if "Used Memory" in l), flush=True)
def upd(note2, note3):
    P="~/joe-link/opt-pullback-phases.json"; d=json.load(open(P))
    d["items"][2]["state"]="done"; d["items"][2]["note"]=note2
    d["items"][3]["state"]="running"; d["items"][3]["note"]=note3
    d["updated"]=datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    open(P,"w",encoding="utf-8").write(json.dumps(d, ensure_ascii=False)+"\n")
    print("PHASES_UPDATED", flush=True)
ok = ("RENDER_OK_SECONDS" in out) and os.path.exists(p)
upd(f"Eevee/Workbench run finished: blender rc={rc}, wall {dur}s, PNG {'written' if os.path.exists(p) else 'MISSING'}, max VRAM by GPU during render {json.dumps(maxvram)}. Visual gate + full verdict in the record.",
    "Visual gate + verdict running.")
print("[done] blender5700-eevee", flush=True)
time.sleep(5)
