import subprocess, os, json, datetime
def run(c,t=60):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return "ERR "+str(e)
print("QTIP_HEALTH", run("curl -s -m 8 http://127.0.0.1:8080/health || echo no-answer"), flush=True)
print("QTIP_PGREP", run("pgrep -af llama-server || echo none"), flush=True)
print("VRAM", run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[[0-9]\\]|Used|Total' | head -12"), flush=True)
print("GPU_USE", run("rocm-smi --showuse 2>/dev/null | head -12"), flush=True)
print("BLENDER_PROCS", run("pgrep -af blender || echo none"), flush=True)
print("TRACKER_PROCS", run("pgrep -af tracker.py || echo none"), flush=True)
print("PB_MD5", run("md5sum ~/pullback-generator/pb_build.py ~/pullback-generator/generate.sh"), flush=True)
print("REC_INVENTORY", run("for c in gst-launch-1.0 gst-inspect-1.0 pipewire pw-record pw-cli wireplumber obs ffmpeg; do printf '%s: ' $c; which $c || echo MISSING; done"), flush=True)
print("PIPEWIRESRC", run("gst-inspect-1.0 pipewiresrc 2>/dev/null | head -3 || echo no-gst-pipewiresrc"), flush=True)
print("MUTTER_DBUS", run("gdbus call --session --dest org.gnome.Mutter.ScreenCast --object-path /org/gnome/Mutter/ScreenCast --method org.freedesktop.DBus.Peer.Ping 2>&1 | head -2", 20), flush=True)
print("PORTAL", run("ls /usr/share/xdg-desktop-portal/portals/ 2>/dev/null; pgrep -af xdg-desktop-portal | head -3"), flush=True)
print("SESSION_ENV", run("echo DISPLAY=$DISPLAY; ls /run/user/1000/bus 2>/dev/null; pgrep -af 'gnome-shell' | head -2"), flush=True)
JL="~/joe-link"
ph=json.load(open(JL+"/opt-pullback-phases.json"))
ph["items"][2]["state"]="running"
ph["items"][2]["note"]="VISUAL FIX RUN (Dec 14, 11:40 PM): the first pilot rendered by the numbers but FAILED as a scene — Cory: 'maybe some moving lights.' Frames showed glow-dot specks over gray shell panels; no Earth, ships, mothership, ground or flashes in frame. STILL-FIRST per Cory's depth order: frame-48 still composed and iterated against a written checklist (limb curved? atmosphere a glowing band? mothership reads as a ship? ships resolve as silhouettes? ground+targets present? starfield seam-free?) — the 96-frame re-run fires only after the still passes."
ph["updated"]=datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
open(JL+"/opt-pullback-phases.json","w").write(json.dumps(ph)+"\n")
print("PHASES_UPDATED", flush=True)
print("[done] pullback-probe2")
