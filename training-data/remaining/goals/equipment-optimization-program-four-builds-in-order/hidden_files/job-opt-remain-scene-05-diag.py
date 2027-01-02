import subprocess
def run(c,t=60):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return "ERR "+str(e)
RUN="~/scene-pilot/run-pilot1"
print("LS", run(f"ls -la {RUN}"))
print("RECLOG", run(f"cat {RUN}/ffmpeg-rec.log 2>/dev/null | head -20; cat {RUN}/desktop-runner.out 2>/dev/null | head -20"))
print("CONSOLE", run("cat ~/scene-pilot/run-pilot1/generate-pilot-console.log"))
print("QTIP", run("pgrep -af llama-server || echo no-server; curl -s -m 5 http://127.0.0.1:8080/health || echo health-failed"))
print("VRAM", run("rocm-smi --showmeminfo vram 2>/dev/null | grep -A1 'GPU\\[0\\]'"))
print("DESKTOP_PROCS", run("pgrep -af 'gnome-text-editor|gnome-terminal|totem|blender' || echo none"))
print("REC_FRAMES", run(f"python3 - <<'PY'\nimport subprocess, statistics\nfor n in (5,30,55):\n    r=subprocess.run(['ffmpeg','-v','error','-ss',str(n),'-i','{RUN}/screen-recording.mp4','-vframes','1','-f','rawvideo','-pix_fmt','gray','-'],capture_output=True)\n    d=r.stdout\n    print('t',n,'bytes',len(d),'mean',round(sum(d)/max(len(d),1),2),'stdev',round(statistics.pstdev(d),2) if len(d)>1000 else 0)\nPY"))
print("[done] scene-diag")
