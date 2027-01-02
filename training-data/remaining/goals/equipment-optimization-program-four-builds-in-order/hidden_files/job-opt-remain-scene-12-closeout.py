import subprocess, os, time
def run(c,t=90):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return "ERR "+str(e)
GEN="~/scene-pilot/robin-hood-generator"; RUN="~/scene-pilot/run-pilot3"
SES="export DISPLAY=:0 XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus"
# 1) screencast stop (proper finalize) if still recording
print("SCREENCAST_STOP", run(SES+"; gdbus call --session --dest org.gnome.Shell.Screencast --object-path /org/gnome/Shell/Screencast --method org.gnome.Shell.Screencast.StopScreencast 2>&1 | head -2; sleep 3"))
print("WEBM_LS", run(f"ls -l {RUN}/screen-recording.webm {RUN}/screencast-start.log; cat {RUN}/screencast-start.log"))
print("WEBM_PROBE", run(f"ffprobe -v error -show_entries stream=codec_name,width,height -show_entries format=duration,size -of default=nw=1 {RUN}/screen-recording.webm 2>&1"))
print("WEBM_STATS", run(f"python3 - <<'PY'\nimport subprocess, statistics\nfor n in (5,120,300,420):\n    r=subprocess.run(['ffmpeg','-v','error','-i','{RUN}/screen-recording.webm','-ss',str(n),'-vframes','1','-f','rawvideo','-pix_fmt','gray','-'],capture_output=True)\n    d=r.stdout; print('t',n,'bytes',len(d),'mean',round(sum(d)/max(len(d),1),2),'stdev',round(statistics.pstdev(d),2) if len(d)>1000 else 0)\nPY",120))
# 2) verify pilot.mp4 + timing
print("PILOT_PROBE", run(f"ffprobe -v error -show_entries stream=codec_name,width,height,r_frame_rate -show_entries format=duration,size -of default=nw=1 {GEN}/pilot.mp4; md5sum {GEN}/pilot.mp4 {GEN}/timing-pilot.json {RUN}/screen-recording.webm; cat {GEN}/timing-pilot.json"))
print("FRAMES", run(f"ls {GEN}/renders/pilot-run/pilot | head -3; ls {GEN}/renders/pilot-run/pilot | wc -l; ls -l --time-style=full-iso {GEN}/renders/pilot-run/pilot | sed -n '2p;$p'"))
# 4) cleanup leftover run-pilot3 chain (exact PIDs from the parent diag + verify by cmdline first)
print("LEFTOVER_BEFORE", run("ps -o pid,cmd -p 1100652,1100756,1100757 2>/dev/null"))
print("CLEANUP", run("kill 1100652 1100756 1100757 2>/dev/null; sleep 2; ps -o pid,cmd -p 1100652,1100756,1100757 2>/dev/null || echo leftovers-gone; pgrep -af 'run-pilot3' || echo no-run-pilot3-procs"))
print("EDITOR_UNTOUCHED", run("pgrep -af gnome-text-editor || echo editor-not-found"))
print("QTIP_STATE (expected down)", run("pgrep -af llama-server || echo qtip-down; curl -s -m 5 http://127.0.0.1:8080/health || echo health-failed-as-expected"))
# transfer server for deliverables (temporary, killed in the finalize job)
subprocess.Popen(["/usr/bin/nohup","python3","-m","http.server","8899","--bind","0.0.0.0","--directory","~/scene-pilot"], stdout=open("~/scene-pilot/http8899.log","ab"), stderr=subprocess.STDOUT, start_new_session=True)
time.sleep(2)
print("HTTP_SERVER", run("curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8899/robin-hood-generator/pilot.mp4"))
print("[done] scene-closeout")
