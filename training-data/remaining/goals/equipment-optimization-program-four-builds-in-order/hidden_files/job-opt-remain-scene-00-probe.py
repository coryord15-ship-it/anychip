import subprocess, os, json, glob, hashlib
def run(c,t=30):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return "ERR "+str(e)
SRC="~/joe-link/joe-link-linux.py"
src=open(SRC).read(); print("SRC_LEN",len(src))
for needle in ["opt-qtip","tabOptQtip","OPTKEYS","OPTLABELS","tabJobs","tabMon","if key not in"]:
    print("NEEDLE",needle,src.count(needle))
# print relevant lines
for i,line in enumerate(src.splitlines()):
    if any(k in line for k in ["OPTKEYS","OPTLABELS","tabOpt","pageOpt","key not in","opt-"]):
        print(f"L{i}: {line[:300]}")
print("PHASES", sorted(os.path.basename(p) for p in glob.glob("~/joe-link/opt-*-phases.json")))
print("QTIP_HEALTH", run("curl -s -m 5 http://127.0.0.1:8080/health; echo; curl -s -m 5 http://127.0.0.1:8080/v1/models | head -c 300"))
print("QTIP_PIDFILE", run("cat ~/qtip-2026/server.pid 2>/dev/null; ps aux | grep -i llama-server | grep -v grep | head -c 500"))
print("BLENDER", run("which blender; blender --version 2>&1 | head -5; dpkg -l blender 2>/dev/null | tail -2"))
print("SESSION", run("echo XDG=$XDG_SESSION_TYPE DESKTOP=$XDG_CURRENT_DESKTOP; loginctl list-sessions 2>/dev/null; ls /tmp/.X11-unix/ 2>/dev/null; echo DISPLAY=$DISPLAY; whoami; id"))
print("CAPTURE_TOOLS", run("which ffmpeg wf-recorder gnome-shell dbus-send 2>/dev/null; ffmpeg -hide_banner -devices 2>/dev/null | grep -i -E 'x11|grab' ; ls /usr/bin/*record* /usr/bin/*screencast* 2>/dev/null"))
print("HOME_LS", run("ls ~/ | head -50; ls ~/robin-hood* ~/scene* 2>/dev/null; ls -d ~/joe-link/*scene* 2>/dev/null; echo ---; ls ~/qtip-2026/ 2>/dev/null"))
print("GPU", run("rocm-smi --showmeminfo vram 2>/dev/null | head -20"))
print("DISK", run("df -h /home | tail -1; free -g | head -2"))
print("[done] scene-probe")
