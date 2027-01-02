import subprocess, os, json, time, datetime, sys
def run(c,t=60):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip(), r.returncode
    except Exception as e: return "ERR "+str(e), -1
def hb(m): print(f"[hb] {m}", flush=True)
GEN="~/scene-pilot/robin-hood-generator"
RUN="~/scene-pilot/run-pilot1"
os.makedirs(RUN, exist_ok=True)
JL="~/joe-link"
# ---------- flag the Q-tip unload IN THE OPEN (phases) BEFORE unloading ----------
now=datetime.datetime.now().strftime("%Y-%m-%d %I:%M %p")
ph=json.load(open(JL+"/opt-scene-phases.json"))
ph["items"][1]["state"]="done"; ph["items"][1]["note"]="record-qtip-2026-tests.md CLOSED Dec 14 under Cory's skip ruling (3 problems NOT RUN by his ruling; final score 22/27 attempted, 0 wrong final answers). Q-tip reloaded by the Q-tip worker (job qtip-10: single server PID 1098084, health OK, smoke 'Tokyo', 40.4 t/s) and confirmed answering by this series (job 03 health check)."
ph["items"][4]["state"]="done"; ph["items"][4]["note"]="FLUID PROBE VERDICT: FAIL \u2014 the box's apt Blender 4.0.2+dfsg-1ubuntu8 aborts on the fluid bake with the SAME fatal error as the VM build: 'Fatal Python error: PyImport_AppendInittab' at bpy.ops.fluid.bake_all() (probe_fluid.py line 101), 9.4 s in, no BAKE DONE, no fluid mesh. Fluid stage is therefore NOT available on this build; the pilot does not use the fluid stage (build_pilot path), so the pilot proceeds. Full-scene fluid shots will need a different Blender build \u2014 flagged for Cory."
ph["items"][5]["state"]="running"; ph["items"][5]["note"]=f"Q-TIP UNLOAD FLAGGED IN THE OPEN at {now} (box time): Q-tip (PID 1098084) is being unloaded NOW so the pilot render can use the 9070 XT's VRAM \u2014 Cory ordered/accepted this tonight and is home steering live. Reload + verify follows immediately after the pilot. Recording: x11grab desktop capture, prompt file open first, Blender in GUI mode."
ph["updated"]=datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
open(JL+"/opt-scene-phases.json","w").write(json.dumps(ph)+"\n")
print("UNLOAD_FLAGGED", now, flush=True)
# ---------- preflight: Q-tip health ----------
out,_=run("curl -s -m 10 http://127.0.0.1:8080/health"); print("QTIP_HEALTH_PRE", out, flush=True)
assert '"ok"' in out, "Q-tip not healthy; aborting pilot before unload"
# ---------- helper files ----------
open(RUN+"/quit_blender.py","w").write("import bpy, time\ntime.sleep(2)\nbpy.ops.wm.quit_blender()\n")
open(RUN+"/blender_gui_wrapper.py","w").write('''import sys, os
args=[a for a in sys.argv[1:] if a!="-b"]
if "--" in args:
    i=args.index("--"); args=args[:i]+["--python","~/scene-pilot/run-pilot1/quit_blender.py"]+args[i:]
os.execv("/usr/bin/blender", ["blender","--window-geometry","60","30","1560","940"]+args)
''')
pilot_runner=f'''#!/bin/bash
export DISPLAY=:0; unset WAYLAND_DISPLAY; export GDK_BACKEND=x11
cd {GEN}
echo "===================================================================="
echo "== SCENE PILOT RUN \u2014 job arrived on this PC (Linux Joe Link agent)"
echo "== $(date '+%Y-%m-%d %I:%M:%S %p %Z')"
echo "== Step 1: unload Q-tip to free the RX 9070 XT VRAM for the render"
echo "===================================================================="
pkill -TERM -x llama-server; sleep 8
pgrep -x llama-server && (pkill -KILL -x llama-server; sleep 4) || true
echo "VRAM after unload:"; rocm-smi --showmeminfo vram 2>/dev/null | grep -A1 "GPU\\[0\\]"
echo "===================================================================="
echo "== Step 2: PILOT \u2014 Blender GUI mode, archer draws his bow (96 frames)"
echo "== one command: BLENDER=<gui wrapper> ./generate.sh pilot"
echo "===================================================================="
BLENDER="python3 {RUN}/blender_gui_wrapper.py" ./generate.sh pilot 2>&1 | tee {RUN}/generate-pilot-console.log
echo "PILOT_EXIT=${{PIPESTATUS[0]}}" | tee {RUN}/pilot-exit.txt
ls -l pilot.mp4 timing-pilot.json 2>/dev/null
echo "== PILOT RUNNER DONE $(date '+%I:%M:%S %p') \u2014 recording continues a few more seconds"
sleep 20
touch {RUN}/pilot-done.marker
sleep 3600
'''
open(RUN+"/pilot_runner.sh","w").write(pilot_runner); os.chmod(RUN+"/pilot_runner.sh",0o755)
desktop_runner=f'''#!/bin/bash
export DISPLAY=:0; unset WAYLAND_DISPLAY; export GDK_BACKEND=x11 MOZ_ENABLE_WAYLAND=0
mkdir -p {RUN}
# prompt file OPEN on screen first (Cory's order)
nohup gnome-text-editor ~/Desktop/SCENE-PROMPT.txt >/dev/null 2>&1 &
sleep 3
# start the screen recording BEFORE the run triggers
ffmpeg -y -hide_banner -loglevel error -f x11grab -framerate 15 -i :0 -c:v libx264 -preset veryfast -pix_fmt yuv420p {RUN}/screen-recording.mp4 > {RUN}/ffmpeg-rec.log 2>&1 &
RECPID=$!
sleep 10
# trigger the run in a visible terminal
gnome-terminal --title "SCENE PILOT RUN" -- bash {RUN}/pilot_runner.sh &
# wait for the pilot to finish
for i in $(seq 1 240); do [ -f {RUN}/pilot-done.marker ] && break; sleep 10; done
sleep 6
# show the finished clip on screen to close the video
xdg-open {GEN}/pilot.mp4 >/dev/null 2>&1 &
sleep 18
kill -INT $RECPID 2>/dev/null; sleep 3
touch {RUN}/recording-done.marker
'''
open(RUN+"/desktop_runner.sh","w").write(desktop_runner); os.chmod(RUN+"/desktop_runner.sh",0o755)
# ---------- preflight capture test with the SAME X11 forcing ----------
out,rc=run("DISPLAY=:0 xdpyinfo | grep dimensions",30); print("DIMS", out, flush=True)
test,_=run(f"export DISPLAY=:0; unset WAYLAND_DISPLAY; export GDK_BACKEND=x11; (gnome-text-editor ~/Desktop/SCENE-PROMPT.txt >/dev/null 2>&1 &) ; sleep 6; ffmpeg -y -hide_banner -loglevel error -f x11grab -video_size 1280x720 -i :0 -t 3 {RUN}/preflight.mp4; pkill -f gnome-text-editor; ffprobe -v error -show_entries format=duration -of csv=p=0 {RUN}/preflight.mp4; ffmpeg -v error -i {RUN}/preflight.mp4 -vf signalstats -f null - 2>&1 | tail -1; python3 -c \"import subprocess; r=subprocess.run(['ffmpeg','-v','error','-i','{RUN}/preflight.mp4','-vf','select=eq(n\\\\,20)','-vframes','1','-f','rawvideo','-pix_fmt','gray','-'],capture_output=True); d=r.stdout; import statistics; print('FRAME_BYTES',len(d),'MEAN',round(sum(d)/max(len(d),1),2),'STDEV',round(statistics.pstdev(d),2) if len(d)>1 else 0)\"",90)
print("PREFLIGHT", test, flush=True)
# ---------- launch desktop runner detached ----------
subprocess.Popen(["/usr/bin/nohup","bash",RUN+"/desktop_runner.sh"], stdout=open(RUN+"/desktop-runner.out","ab"), stderr=subprocess.STDOUT, start_new_session=True, env={**os.environ,"DISPLAY":":0"})
print("DESKTOP_RUNNER_LAUNCHED", flush=True)
# ---------- poll for completion ----------
deadline=time.time()+3000; done=False
while time.time()<deadline:
    time.sleep(30)
    if os.path.exists(RUN+"/recording-done.marker"): done=True; break
    hb(f"waiting pilot... marker={os.path.exists(RUN+'/pilot-done.marker')} t+{int(3000-(deadline-time.time()))}s")
print("RUNNER_DONE", done, flush=True)
time.sleep(5)
print(run(f"ls -l {GEN}/pilot.mp4 {GEN}/timing-pilot.json {RUN}/screen-recording.mp4 2>&1")[0], flush=True)
print("TIMING", run(f"cat {GEN}/timing-pilot.json 2>/dev/null")[0], flush=True)
print("PILOT_MP4_PROBE", run(f"ffprobe -v error -show_entries stream=codec_name,width,height,r_frame_rate -show_entries format=duration,size -of default=nw=1 {GEN}/pilot.mp4 2>&1")[0], flush=True)
print("REC_PROBE", run(f"ffprobe -v error -show_entries stream=codec_name,width,height -show_entries format=duration,size -of default=nw=1 {RUN}/screen-recording.mp4 2>&1")[0], flush=True)
print("PILOT_FRAMES", run(f"ls {GEN}/renders/pilot-run/pilot 2>/dev/null | wc -l; tail -5 {RUN}/generate-pilot-console.log 2>/dev/null; cat {RUN}/pilot-exit.txt 2>/dev/null")[0], flush=True)
print("NET", run("ss -tpn 2>/dev/null | grep -v 127.0.0.1 | head -5; echo net-check-done")[0], flush=True)
print("[done] scene-pilot")
