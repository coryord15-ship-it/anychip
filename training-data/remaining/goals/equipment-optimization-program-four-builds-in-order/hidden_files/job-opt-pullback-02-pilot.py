import subprocess, os, json, time, datetime
def run(c,t=60):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip(), r.returncode
    except Exception as e: return "ERR "+str(e), -1
def hb(m): print(f"[hb] {m}", flush=True)
GEN="~/pullback-generator"
RUN="~/pullback-runs/pilot1"
os.makedirs(RUN, exist_ok=True)
JL="~/joe-link"
SES="export DISPLAY=:0 XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus"
now=datetime.datetime.now().strftime("%Y-%m-%d %I:%M %p")
# ---------- plant the Q-tip unload flag IN THE OPEN before anything ----------
ph=json.load(open(JL+"/opt-pullback-phases.json"))
ph["items"][4]["state"]="running"; ph["items"][4]["note"]=f"Q-TIP UNLOAD FLAGGED IN THE OPEN at {now} (box time): Q-tip is being unloaded for the pilot render block so the RX 9070 XT is free for Eevee. Reload + verify follows immediately after the pilot (separate job). Cory is away; this follows his standing rule (flag first, reload right after) and tonight's accepted pattern."
ph["items"][2]["state"]="running"; ph["items"][2]["note"]=f"Pilot run started {now}: swarm beat, 96 frames, 960x540, identical path (build -> tracker -> GNOME screencast recording -> render -> assemble)."
ph["updated"]=datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
open(JL+"/opt-pullback-phases.json","w").write(json.dumps(ph)+"\n")
print("UNLOAD_FLAGGED", now, flush=True)
# ---------- Q-tip probe + unload ----------
print("QTIP_PGREP", run("pgrep -af llama-server || echo none-running")[0], flush=True)
print("QTIP_HEALTH_PRE", run("curl -s -m 10 http://127.0.0.1:8080/health || echo health-no-answer")[0], flush=True)
print("QTIP_PIDFILE", run("cat ~/qtip-2026/server.pid 2>/dev/null || echo no-pidfile")[0], flush=True)
print("UNLOAD", run("pkill -TERM -x llama-server; sleep 8; pgrep -x llama-server && (pkill -KILL -x llama-server; sleep 4) || true; pgrep -x llama-server || echo qtip-down-confirmed")[0], flush=True)
print("VRAM_AFTER_UNLOAD", run("rocm-smi --showmeminfo vram 2>/dev/null | grep -A1 'GPU\\[0\\]'")[0], flush=True)
# ---------- helper files ----------
open(RUN+"/quit_blender.py","w").write("import bpy, time\ntime.sleep(2)\nbpy.ops.wm.quit_blender()\n")
wrap='''#!/usr/bin/env python3
import sys, os
args=[a for a in sys.argv[1:] if a!="-b"]
if "--" in args:
    i=args.index("--"); args=args[:i]+["--python","'''+RUN+'''/quit_blender.py"]+args[i:]
os.execv("~/blender-4.0.2-linux-x64/blender", ["blender","--enable-autoexec","--window-geometry","60","30","1560","940"]+args)
'''
open(RUN+"/blender-gui","w").write(wrap); os.chmod(RUN+"/blender-gui",0o755)
pilot_runner=f'''#!/bin/bash
export DISPLAY=:0
cd {GEN}
echo "===================================================================="
echo "== THE PULLBACK — PILOT RUN (swarm beat, 96 frames, 960x540)"
echo "== job arrived on this PC via the Linux Joe Link agent"
echo "== $(date '+%Y-%m-%d %I:%M:%S %p %Z')"
echo "== Q-tip was unloaded for this render block (flagged in the open"
echo "== on the PULLBACK watch tab); it reloads right after the pilot."
echo "===================================================================="
BLENDER="{RUN}/blender-gui" ./generate.sh pilot 2>&1 | tee {RUN}/generate-pilot-console.log
echo "GENERATE_EXIT=${{PIPESTATUS[0]}}" | tee {RUN}/generate-exit.txt
ls -l pullback-pilot.mp4 timing-pilot.json 2>/dev/null
echo "== PILOT RUNNER DONE $(date '+%I:%M:%S %p') — recording keeps rolling a few more seconds"
sleep 12
touch {RUN}/pilot-done.marker
sleep 3600
'''
open(RUN+"/pilot_runner.sh","w").write(pilot_runner); os.chmod(RUN+"/pilot_runner.sh",0o755)
desktop_runner=f'''#!/bin/bash
{SES}
mkdir -p {RUN}
rm -f {RUN}/pilot-done.marker {RUN}/recording-done.marker {RUN}/screen-recording.webm
gdbus call --session --dest org.gnome.Shell.Screencast --object-path /org/gnome/Shell/Screencast --method org.gnome.Shell.Screencast.StopScreencast >/dev/null 2>&1
# prompt file OPEN on screen first (this scene's own prompt; SCENE-PROMPT.txt untouched)
nohup gnome-text-editor ~/Desktop/PULLBACK-PROMPT.txt >/dev/null 2>&1 &
sleep 3
# live tracker window (part of the recording)
cd {GEN} && nohup gnome-terminal --title "PULLBACK TRACKER" --zoom=1.7 -- python3 tracker.py status.json >/dev/null 2>&1 &
sleep 2
# start the screen recording BEFORE the run triggers
REC=$(gdbus call --session --dest org.gnome.Shell.Screencast --object-path /org/gnome/Shell/Screencast --method org.gnome.Shell.Screencast.Screencast "{RUN}/screen-recording.webm" "{{'draw-cursor': <true>, 'framerate': <uint32 15>}}" 2>&1)
echo "SCREENCAST_START $REC" > {RUN}/screencast.log
case "$REC" in
  *true*) echo "screencast ok (framerate option)" >> {RUN}/screencast.log ;;
  *) gdbus call --session --dest org.gnome.Shell.Screencast --object-path /org/gnome/Shell/Screencast --method org.gnome.Shell.Screencast.Screencast "{RUN}/screen-recording.webm" "{{'draw-cursor': <true>}}" >> {RUN}/screencast.log 2>&1 ;;
esac
sleep 5
# trigger the run in a visible terminal
gnome-terminal --title "PULLBACK PILOT RUN" -- bash {RUN}/pilot_runner.sh &
for i in $(seq 1 160); do [ -f {RUN}/pilot-done.marker ] && break; sleep 15; done
sleep 6
# closing shot: the finished pilot clip on screen
xdg-open {GEN}/pullback-pilot.mp4 >/dev/null 2>&1 &
sleep 14
gdbus call --session --dest org.gnome.Shell.Screencast --object-path /org/gnome/Shell/Screencast --method org.gnome.Shell.Screencast.StopScreencast >> {RUN}/screencast.log 2>&1
sleep 4
touch {RUN}/recording-done.marker
'''
open(RUN+"/desktop_runner.sh","w").write(desktop_runner); os.chmod(RUN+"/desktop_runner.sh",0o755)
subprocess.Popen(["/usr/bin/nohup","bash",RUN+"/desktop_runner.sh"], stdout=open(RUN+"/desktop-runner.out","ab"), stderr=subprocess.STDOUT, start_new_session=True, env={**os.environ,"DISPLAY":":0","XDG_RUNTIME_DIR":"/run/user/1000","DBUS_SESSION_BUS_ADDRESS":"unix:path=/run/user/1000/bus"})
print("DESKTOP_RUNNER_LAUNCHED", flush=True)
# ---------- wait with liveness checks ----------
FRAMES=GEN+"/renders/pilot"
t_start=time.time(); last_frames=-1; last_change=time.time(); dead=False
while time.time()-t_start < 3300:
    time.sleep(30)
    if os.path.exists(RUN+"/recording-done.marker"): break
    nf=len([x for x in os.listdir(FRAMES) if x.endswith(".png")]) if os.path.isdir(FRAMES) else 0
    alive,_=run("pgrep -f 'blender-4.0.2-linux-x64/blender' >/dev/null && echo 1 || echo 0",20)
    if nf!=last_frames: last_frames=nf; last_change=time.time()
    stall=time.time()-last_change
    hb(f"t+{int(time.time()-t_start)}s frames={nf} blender_alive={alive.strip()} stall={int(stall)}s marker={os.path.exists(RUN+'/pilot-done.marker')}")
    if time.time()-t_start>300 and nf==0 and alive.strip()=="0" and not os.path.exists(RUN+"/pilot-done.marker"):
        print("LIVENESS_ABORT: no blender process, zero frames after 5 min — chain is DEAD, not slow", flush=True); dead=True; break
    if nf>0 and stall>480 and alive.strip()=="0" and not os.path.exists(RUN+"/pilot-done.marker"):
        print("LIVENESS_ABORT: frames stalled 8 min and blender gone", flush=True); dead=True; break
print("WAITER_EXIT dead=", dead, flush=True)
time.sleep(3)
print(run(f"ls -l {GEN}/pullback-pilot.mp4 {GEN}/timing-pilot.json {RUN}/screen-recording.webm 2>&1; cat {RUN}/generate-exit.txt 2>/dev/null")[0], flush=True)
print("TIMING", run(f"cat {GEN}/timing-pilot.json 2>/dev/null")[0], flush=True)
print("PILOT_PROBE", run(f"ffprobe -v error -show_entries stream=codec_name,width,height,r_frame_rate -show_entries format=duration,size -of default=nw=1 {GEN}/pullback-pilot.mp4 2>&1")[0], flush=True)
print("REC_PROBE", run(f"ffprobe -v error -show_entries format=duration,size -of default=nw=1 {RUN}/screen-recording.webm 2>&1")[0], flush=True)
print("REC_FRAMES", run(f"ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 {RUN}/screen-recording.webm 2>&1")[0], flush=True)
open(RUN+"/recstats.py","w").write("""import subprocess, statistics
for n in (30, 300, 900):
    r=subprocess.run(['ffmpeg','-v','error','-i','"""+RUN+"""/screen-recording.webm','-vf',f"select='eq(n\\\\,{n})'",'-vframes','1','-f','rawvideo','-pix_fmt','gray','-'],capture_output=True)
    d=r.stdout
    if d: print('frame',n,'bytes',len(d),'MEAN',round(sum(d)/len(d),2),'STDEV',round(statistics.pstdev(d),2))
    else: print('frame',n,'NO-DATA')
""")
print("REC_STATS", run(f"python3 {RUN}/recstats.py",180)[0], flush=True)
print("CONSOLE_TAIL", run(f"tail -6 {RUN}/generate-pilot-console.log 2>/dev/null")[0], flush=True)
print("[done] pullback-pilot")
