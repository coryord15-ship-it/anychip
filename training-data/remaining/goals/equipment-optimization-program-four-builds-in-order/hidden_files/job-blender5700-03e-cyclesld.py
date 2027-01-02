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
sys.stdout = Tee(sys.__stdout__, open(SCR+"/cycles2_job.log", "w"))
def run(c,t=60):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t,executable="/bin/bash")
        return (r.stdout+r.stderr).strip()
    except subprocess.TimeoutExpired:
        return f"TIMEOUT {c[:60]}"
print("LIBAMDHP:", run("ls -la /opt/rocm/lib/libamdhip* 2>/dev/null; ldconfig -p | grep -i amdhip | head -4"), flush=True)
print("CRASH_TXT_HEAD:", run("head -12 /tmp/blender.crash.txt 2>/dev/null || echo NO_CRASH_FILE"), flush=True)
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
env=dict(os.environ); env["LD_LIBRARY_PATH"]="/opt/rocm/lib:"+env.get("LD_LIBRARY_PATH","")
t0=time.time()
try:
    r=subprocess.run([BL,"-b","--factory-startup","-noaudio","--python",SCR+"/cycles_pin.py"],
                     capture_output=True,text=True,timeout=1800,env=env)
    out=r.stdout+r.stderr; rc=r.returncode
except subprocess.TimeoutExpired:
    out="BLENDER_TIMEOUT_1800s"; rc=-99
dur=round(time.time()-t0,1)
stop.set(); th.join(timeout=5)
open(SCR+"/cycles2_blender.log","w").write(out)
print("BLENDER_RC", rc, "WALL_SECONDS", dur, flush=True)
head=[l for l in out.splitlines() if re.search(r"BLENDER_VERSION|DEVICE_REFRESH|DEVICES_ENUMERATED|DEVICE:|DEVICE_AFTER|MATCHED|VERDICT|RENDER_OK|EXCEPTION|Error|HIP|gfx", l)]
print("--- ENUM LINES ---", flush=True)
for l in head[:30]: print(l[:220], flush=True)
p=SCR+"/cycles_5700.png"
print("PNG:", (os.path.getsize(p) if os.path.exists(p) else "MISSING"), "bytes", flush=True)
print("MAX_VRAM_BYTES_BY_GPU_DURING_RENDER", json.dumps(maxvram), flush=True)
print("[done] blender5700-cyclesld", flush=True)
time.sleep(5)
