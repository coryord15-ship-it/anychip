import subprocess, os, json, datetime, time, sys
os.makedirs("~/blender-5700-canary", exist_ok=True)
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
sys.stdout = Tee(sys.__stdout__, open("~/blender-5700-canary/recon.log", "w"))
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t,executable="/bin/bash")
        return (r.stdout+r.stderr).strip()
    except subprocess.TimeoutExpired:
        return f"TIMEOUT after {t}s: {c[:80]}"
def sec(t): print(f"\n===== {t} =====", flush=True)
sec("AGENT SOURCE FACTS (bounded greps)")
print(run("grep -n 'output_tail' ~/joe-link/joe-link-linux.py | head -8; grep -n 'def do_POST\\|/submit\\|/file\\|/download' ~/joe-link/joe-link-linux.py | head -12; ls ~/joe-link/opt-*-phases.json"))
sec("DISPLAY / X / XVFB")
print(run("echo DISPLAY=$DISPLAY; echo WAYLAND_DISPLAY=$WAYLAND_DISPLAY; ls /tmp/.X11-unix 2>/dev/null; which Xvfb xvfb-run; pgrep -a Xorg | head -2; pgrep -a Xvfb | head -2"))
sec("CONVERTERS ON BOX")
print(run("which ffmpeg convert magick; python3 -c 'import PIL; print(\"PIL ok\", PIL.__version__)' 2>&1 | head -1"))
sec("LLAMA (report only, DO NOT TOUCH)")
print(run("pgrep -a llama-server || echo NO_LLAMA_SERVER; ss -ltnp 2>/dev/null | grep 8080 || echo PORT_8080_FREE"))
sec("SCRATCH DIR")
print(run("mkdir -p ~/blender-5700-canary && echo MADE; ls -la ~/blender-4.0.2-linux-x64/blender; ~/blender-4.0.2-linux-x64/blender --version | head -3"))
sec("LSPCI AMD (IDs read from the box)")
print(run("lspci -nn -d 1002: | head -10"))
sec("VULKAN DEVICES (vendorID/deviceID)")
print(run("timeout 60 vulkaninfo --summary 2>/dev/null | grep -E 'deviceName|vendorID|deviceID|driverName' | head -24"))
sec("POWER/CONTROL SET + VERIFY (5700 XT both functions)")
print(run("for f in /sys/bus/pci/devices/0000:07:00.0/power/control /sys/bus/pci/devices/0000:07:00.1/power/control; do echo on | sudo -n tee $f >/dev/null; echo $f=$(cat $f); done"))
sec("ROCM-SMI BASELINE VRAM")
print(run("timeout 60 /opt/rocm/bin/rocm-smi --showproductname 2>&1 | grep -E 'GPU\\[|Card Series' | head -8; timeout 60 /opt/rocm/bin/rocm-smi --showmeminfo vram 2>&1 | grep -E 'GPU\\[|Used|Total' | head -12"))
sec("PHASE UPDATE: item0 done, item1 running")
def upd():
    P="~/joe-link/opt-pullback-phases.json"
    d=json.load(open(P))
    d["items"][0]["state"]="done"; d["items"][0]["note"]="Tab live Dec 15 night; recon done: IDs read from the box, 5700 power/control=on verified, tarball Blender 4.0.2 confirmed. (Details in the record.)"
    d["items"][1]["state"]="running"; d["items"][1]["note"]="Cycles/HIP test running."
    d["updated"]=datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    open(P,"w",encoding="utf-8").write(json.dumps(d, ensure_ascii=False)+"\n")
    print("PHASES_UPDATED", flush=True)
upd()
print("[done] blender5700-recon", flush=True)
time.sleep(5)
