import subprocess, os, json, datetime, base64, hashlib
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip(), r.returncode
    except Exception as e: return "ERR "+str(e), -1
GEN="~/pullback-generator"
os.makedirs(GEN, exist_ok=True)
data=base64.b64decode('TRAINING_PAYLOAD payloads/dcf3e2a9a404d9cd.b64.txt')
open("/tmp/pb-pkg.tgz","wb").write(data)
print("PKG_MD5", hashlib.md5(data).hexdigest(), len(data), flush=True)
out,rc=run(f"tar xzf /tmp/pb-pkg.tgz -C {GEN} && chmod +x {GEN}/generate.sh && ls -la {GEN}")
print("EXTRACT", out, flush=True); assert rc==0
print("BLENDER_VER", run("~/blender-4.0.2-linux-x64/blender --version | head -2")[0], flush=True)
print("FFMPEG", run("ffmpeg -version 2>/dev/null | head -1; ffprobe -version 2>/dev/null | head -1")[0], flush=True)
print("GNOME_TERMINAL", run("which gnome-terminal gdbus xdotool; pgrep -af joe-hands | head -2; ls ~/joe-hands 2>/dev/null | head")[0], flush=True)
# prompt file to Desktop (SCENE-PROMPT.txt stays untouched)
out,rc=run(f"cp {GEN}/PULLBACK-PROMPT.txt ~/Desktop/PULLBACK-PROMPT.txt && ls -l ~/Desktop/")
print("DESKTOP", out, flush=True)
# Q-tip state (must be UP before any pilot unload decision)
print("QTIP_HEALTH", run("curl -s -m 8 http://127.0.0.1:8080/health; cat ~/qtip-2026/server.pid 2>/dev/null")[0], flush=True)
print("GPU0_VRAM", run("rocm-smi --showmeminfo vram 2>/dev/null | grep -A1 'GPU\\[0\\]'")[0], flush=True)
# phases: item 1 done
JL="~/joe-link"
ph=json.load(open(JL+"/opt-pullback-phases.json"))
ph["items"][0]["state"]="done"; ph["items"][0]["note"]="Tab live Dec 14, 11:1x PM (job pullback-00: PULLBACK added, all 19 pre-existing phase files byte-unchanged, agent restarted at an idle gap)."
ph["items"][1]["state"]="done"; ph["items"][1]["note"]="Package transferred to ~/pullback-generator (pb_build.py, generate.sh, tracker.py + timing_harness dual-write, assemble.py, sfx.py, compare.py). Tarball Blender 4.0.2 verified on the box. PULLBACK-PROMPT.txt on the Desktop; SCENE-PROMPT.txt untouched."
ph["updated"]=datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
open(JL+"/opt-pullback-phases.json","w").write(json.dumps(ph)+"\n")
print("PHASES_UPDATED", flush=True)
print("[done] pullback-transfer")
