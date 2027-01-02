import subprocess, os, json, time, datetime
def run(c,t=60):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip(), r.returncode
    except Exception as e: return "ERR "+str(e), -1
def hb(m): print(f"[hb] {m}", flush=True)
GEN="~/scene-pilot/robin-hood-generator"
RUN="~/scene-pilot/run-pilot2"
os.makedirs(RUN, exist_ok=True)
SES="export DISPLAY=:0 XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus"
# ---------- executable GUI wrapper (generate.sh quotes "$BLENDER": must be ONE path) ----------
wrap=f"""#!/usr/bin/env python3
import sys, os
args=[a for a in sys.argv[1:] if a!="-b"]
if "--" in args:
    i=args.index("--"); args=args[:i]+["--python","{RUN}/quit_blender.py"]+args[i:]
os.execv("/usr/bin/blender", ["blender","--window-geometry","60","30","1560","940"]+args)
"""
open(RUN+"/blender-gui","w").write(wrap); os.chmod(RUN+"/blender-gui",0o755)
open(RUN+"/quit_blender.py","w").write("import bpy, time\ntime.sleep(2)\nbpy.ops.wm.quit_blender()\n")
pilot_runner=f'''#!/bin/bash
export DISPLAY=:0
cd {GEN}
echo "===================================================================="
echo "== SCENE PILOT RUN (attempt 2) \u2014 job arrived on this PC"
echo "== $(date '+%Y-%m-%d %I:%M:%S %p %Z')"
echo "== Q-tip was unloaded in attempt 1 (flagged in the open at 10:05 PM);"
echo "== VRAM check before render:"
echo "===================================================================="
pgrep -x llama-server || echo "no llama-server running (VRAM free for the render)"
rocm-smi --showmeminfo vram 2>/dev/null | grep -A1 "GPU\\[0\\]"
echo "===================================================================="
echo "== PILOT \u2014 Blender GUI mode: archer draws his bow, 96 frames"
echo "== one command: BLENDER=<gui wrapper> ./generate.sh pilot"
echo "===================================================================="
BLENDER={RUN}/blender-gui ./generate.sh pilot
echo "GENERATE_EXIT=$?"
ls -l pilot.mp4 timing-pilot.json
echo "== PILOT RUNNER DONE $(date '+%I:%M:%S %p')"
touch {RUN}/pilot-done.marker
sleep 3600
'''
open(RUN+"/pilot_runner.sh","w").write(pilot_runner); os.chmod(RUN+"/pilot_runner.sh",0o755)
desktop_runner=f'''#!/bin/bash
{SES}
mkdir -p {RUN}
rm -f {RUN}/pilot-done.marker {RUN}/recording-done.marker
# 1) prompt file OPEN on screen first
nohup gnome-text-editor ~/Desktop/SCENE-PROMPT.txt >/dev/null 2>&1 &
sleep 4
# 2) start GNOME compositor screen recording BEFORE the run triggers
gdbus call --session --dest org.gnome.Shell.Screencast --object-path /org/gnome/Shell/Screencast --method org.gnome.Shell.Screencast.Screencast '{RUN}/screen-recording.webm' '{{}}' > {RUN}/screencast-start.log 2>&1
sleep 10
# 3) trigger the run in a visible terminal (output also tee'd to a log)
gnome-terminal --title "SCENE PILOT RUN" -- bash -c "bash {RUN}/pilot_runner.sh 2>&1 | tee {RUN}/runner.log; sleep 3600" &
# 4) wait for the pilot to finish
for i in $(seq 1 280); do [ -f {RUN}/pilot-done.marker ] && break; sleep 10; done
sleep 6
# 5) show the finished clip on screen to close the video
xdg-open {GEN}/pilot.mp4 >/dev/null 2>&1 &
sleep 20
# 6) stop the recording
gdbus call --session --dest org.gnome.Shell.Screencast --object-path /org/gnome/Shell/Screencast --method org.gnome.Shell.Screencast.StopScreencast > {RUN}/screencast-stop.log 2>&1
sleep 3
touch {RUN}/recording-done.marker
'''
open(RUN+"/desktop_runner.sh","w").write(desktop_runner); os.chmod(RUN+"/desktop_runner.sh",0o755)
subprocess.Popen(["/usr/bin/nohup","bash",RUN+"/desktop_runner.sh"], stdout=open(RUN+"/desktop-runner.out","ab"), stderr=subprocess.STDOUT, start_new_session=True, env={**os.environ,"DISPLAY":":0","XDG_RUNTIME_DIR":"/run/user/1000","DBUS_SESSION_BUS_ADDRESS":"unix:path=/run/user/1000/bus"})
print("DESKTOP_RUNNER2_LAUNCHED", flush=True)
deadline=time.time()+3300; done=False
while time.time()<deadline:
    time.sleep(30)
    if os.path.exists(RUN+"/recording-done.marker"): done=True; break
    hb(f"waiting pilot2... done_marker={os.path.exists(RUN+'/pilot-done.marker')}")
print("RUNNER_DONE", done, flush=True)
time.sleep(3)
print(run(f"ls -l {GEN}/pilot.mp4 {GEN}/timing-pilot.json {RUN}/screen-recording.webm; cat {RUN}/screencast-start.log {RUN}/screencast-stop.log")[0], flush=True)
print("TIMING", run(f"cat {GEN}/timing-pilot.json")[0], flush=True)
print("PILOT_PROBE", run(f"ffprobe -v error -show_entries stream=codec_name,width,height -show_entries format=duration,size -of default=nw=1 {GEN}/pilot.mp4")[0], flush=True)
print("REC_PROBE", run(f"ffprobe -v error -show_entries stream=codec_name,width,height -show_entries format=duration,size -of default=nw=1 {RUN}/screen-recording.webm")[0], flush=True)
print("REC_STATS", run(f"python3 - <<'PY'\nimport subprocess, statistics\nfor n in (5,60,120,240):\n    r=subprocess.run(['ffmpeg','-v','error','-i','{RUN}/screen-recording.webm','-ss',str(n),'-vframes','1','-f','rawvideo','-pix_fmt','gray','-'],capture_output=True)\n    d=r.stdout; print('t',n,'bytes',len(d),'mean',round(sum(d)/max(len(d),1),2),'stdev',round(statistics.pstdev(d),2) if len(d)>1000 else 0)\nPY",120)[0], flush=True)
print("RUNNER_LOG_TAIL", run(f"tail -25 {RUN}/runner.log 2>/dev/null; ls {GEN}/renders/pilot-run/pilot | wc -l")[0], flush=True)
print("[done] scene-pilot2")
