import subprocess
def run(c,t=60):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return "ERR "+str(e)
print("PROCS", run("ps aux | grep -E 'blender|desktop_runner|pilot_runner|llama-server|gnome-text-editor|gnome-terminal' | grep -v grep | cut -c1-160"))
print("QTIP", run("curl -s -m 8 http://127.0.0.1:8080/health; echo; cat ~/qtip-2026/server.pid"))
print("PILOT_FILES", run("ls -l ~/scene-pilot/robin-hood-generator/pilot.mp4 ~/scene-pilot/robin-hood-generator/timing-pilot.json ~/scene-pilot/run-pilot2/screen-recording.webm 2>&1; cat ~/scene-pilot/robin-hood-generator/timing-pilot.json 2>/dev/null"))
print("RUNNER_LOG", run("tail -20 ~/scene-pilot/run-pilot2/runner.log 2>/dev/null"))
print("VRAM", run("rocm-smi --showmeminfo vram 2>/dev/null | grep -A1 'GPU\\[0\\]'"))
print("[done] scene-state")
