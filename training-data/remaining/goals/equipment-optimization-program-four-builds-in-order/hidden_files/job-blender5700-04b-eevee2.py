import subprocess, os, re, threading, time, json, sys
SCR="~/blender-5700-canary"; BL="~/blender-4.0.2-linux-x64/blender"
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
sys.stdout = Tee(sys.__stdout__, open(SCR+"/eevee2_job.log", "w"))
PIN=f'''
import bpy, time, gpu, traceback
print("BLENDER_VERSION", bpy.app.version_string, flush=True)
try:
    print("GPU_VENDOR", gpu.platform.vendor_get(), flush=True)
    print("GPU_RENDERER", gpu.platform.renderer_get(), flush=True)
    print("GPU_VERSION", gpu.platform.version_get(), flush=True)
    print("GPU_DEVICE_TYPE", gpu.platform.device_type_get(), flush=True)
except Exception as e:
    print("GPU_PLATFORM_FAILED", repr(e), flush=True)
scene = bpy.context.scene
used = None
for eng in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT", "BLENDER_WORKBENCH"):
    try:
        scene.render.engine = eng; used = eng; break
    except Exception as e:
        print("ENGINE_REJECTED", eng, repr(e), flush=True)
print("ENGINE_USED", used, flush=True)
if used and "EEVEE" in used:
    scene.eevee.taa_render_samples = 32
scene.render.resolution_x = 640
scene.render.resolution_y = 480
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.filepath = "{SCR}/eevee2_5700.png"
t0 = time.time()
try:
    for i in range(8):
        bpy.ops.render.render(write_still=True)
        print("RENDER_PASS", i+1, "elapsed", round(time.time()-t0, 2), flush=True)
    print("RENDER_OK_SECONDS", round(time.time()-t0, 2), flush=True)
except Exception:
    print("EEVEE_TEST_EXCEPTION", flush=True)
    traceback.print_exc()
print("PIN_SCRIPT_END", flush=True)
'''
open(SCR+"/eevee2_pin.py","w").write(PIN)
def cardmap():
    m={}
    import glob
    for d in glob.glob("/sys/class/drm/card[0-9]*/device"):
        try:
            dev=open(d+"/device").read().strip()
            m[d.split("/")[-2]]=dev
        except Exception: pass
    return m
CM=cardmap(); print("CARDMAP", json.dumps(CM), flush=True)
def run_variant(label, extra_args, env_extra):
    maxv={}
    stop=threading.Event()
    def sampler():
        while not stop.is_set():
            for card in CM:
                try:
                    v=int(open(f"/sys/class/drm/{card}/device/mem_info_vram_used").read().strip())
                    if v>maxv.get(card,0): maxv[card]=v
                except Exception: pass
            stop.wait(0.1)
    th=threading.Thread(target=sampler,daemon=True); th.start()
    env=dict(os.environ); env.update(env_extra)
    t0=time.time()
    try:
        r=subprocess.run([BL,"-b","--factory-startup","-noaudio"]+extra_args+["--python",SCR+"/eevee2_pin.py"],
                         capture_output=True,text=True,timeout=900,env=env)
        out=r.stdout+r.stderr; rc=r.returncode
    except subprocess.TimeoutExpired:
        out="BLENDER_TIMEOUT_900s"; rc=-99
    dur=round(time.time()-t0,1)
    stop.set(); th.join(timeout=3)
    print(f"=== VARIANT {label} RC {rc} WALL {dur}s ===", flush=True)
    open(SCR+f"/eevee2_{label}_blender.log","w").write(out)
    keep=[l for l in out.splitlines() if re.search(r"GPU_|ENGINE|RENDER_OK|RENDER_PASS|EXCEPTION|Error|error|Failed|Saved:|PIN_SCRIPT_END", l)]
    for l in keep[-25:]: print(l[:220], flush=True)
    print(f"MAX_VRAM_SYSFS_{label}", json.dumps({c:(maxv.get(c), CM[c]) for c in CM}), flush=True)
    return rc, out
rc1,out1=run_variant("vulkan", ["--gpu-backend","vulkan"], {"MESA_VK_DEVICE_SELECT":"1002:731f"})
rc2,out2=run_variant("opengl", [], {"DRI_PRIME":"pci-0000_07_00_0"})
p=SCR+"/eevee2_5700.png"
print("PNG:", (os.path.getsize(p) if os.path.exists(p) else "MISSING"), "bytes", flush=True)
print("[done] blender5700-eevee2", flush=True)
time.sleep(5)
