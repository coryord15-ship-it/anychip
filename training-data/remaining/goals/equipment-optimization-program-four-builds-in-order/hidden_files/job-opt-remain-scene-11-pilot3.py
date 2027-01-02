import subprocess, os, json, time, datetime, base64, hashlib
def run(c,t=60):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip(), r.returncode
    except Exception as e: return "ERR "+str(e), -1
def hb(m): print(f"[hb] {m}", flush=True)
GEN="~/scene-pilot/robin-hood-generator"
RUN="~/scene-pilot/run-pilot3"
os.makedirs(RUN, exist_ok=True)
SES="export DISPLAY=:0 XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus"
print("ORPHAN_KILL", run("pkill -f 'run-pilot2/desktop_runner.sh'; sleep 2; pgrep -af desktop_runner || echo orphan-gone")[0], flush=True)
print("STOP_OLD_SCREENCAST", run(SES+"; gdbus call --session --dest org.gnome.Shell.Screencast --object-path /org/gnome/Shell/Screencast --method org.gnome.Shell.Screencast.StopScreencast 2>&1 | head -2")[0], flush=True)
print("EDITOR_STATE (left untouched)", run("pgrep -af gnome-text-editor || echo editor-not-running")[0], flush=True)
data=base64.b64decode('TRAINING_PAYLOAD payloads/91a8ffb851befab6.b64.txt')
open(GEN+"/rh_build.py","wb").write(data)
h=hashlib.md5(open(GEN+"/rh_build.py","rb").read()).hexdigest()
print("PATCHED_RH_BUILD_MD5", h, "MATCH", h=="00ce86fe5ecf559d9b2a39ebcf0898c4", flush=True)
assert h=="00ce86fe5ecf559d9b2a39ebcf0898c4"
JL="~/joe-link"
now=datetime.datetime.now().strftime("%Y-%m-%d %I:%M %p")
ph=json.load(open(JL+"/opt-scene-phases.json"))
ph["items"][5]["state"]="running"
ph["items"][5]["note"]="Attempt 1 (10:06 PM): generate.sh quoted-BLENDER bug, no run. Attempt 2 (10:10 PM, APT blender, GUI): rh_build.py crashed in GUI mode (bpy.context.object AttributeError in box(), line 141) - zero frames. FIXES for attempt 3: official blender.org 4.0.2 tarball build (fluid probe PASSED on it: BAKE DONE 5.6 s, 976 fluid verts) + _just_created() context patch applied to BOTH the box copy and the source package (md5 00ce86fe5ecf559d9b2a39ebcf0898c4) + liveness-checked waiter (frames landing / blender alive, loud abort). Q-TIP UNLOAD FLAGGED IN THE OPEN at "+now+" (box time): the ONE authorized deliberate unload - Q-tip (PID from server.pid, reloaded by its own crew after attempt 1) is stopped by targeted PID kill at the pilot step only; reload + verification follows immediately after the pilot."
ph["updated"]=datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
open(JL+"/opt-scene-phases.json","w").write(json.dumps(ph)+"\n")
print("UNLOAD_FLAGGED_AGAIN", now, flush=True)
pid=open("~/qtip-2026/server.pid").read().strip()
print("QTIP_PRE", run("curl -s -m 8 http://127.0.0.1:8080/health")[0], "PID", pid, flush=True)
print("UNLOAD", run(f"kill -TERM {pid}; for i in $(seq 1 12); do kill -0 {pid} 2>/dev/null || {{ echo dead; break; }}; sleep 5; done; kill -0 {pid} 2>/dev/null && echo STILL-ALIVE || echo confirmed-down")[0], flush=True)
print("VRAM_AFTER_UNLOAD", run("rocm-smi --showmeminfo vram 2>/dev/null | grep -A1 'GPU\\[0\\]'")[0], flush=True)
wrap="#!/usr/bin/env python3\nimport sys, os\nargs=[a for a in sys.argv[1:] if a!='-b']\nif '--' in args:\n    i=args.index('--'); args=args[:i]+['--python','"+RUN+"/quit_blender.py']+args[i:]\nos.execv('~/blender-4.0.2-linux-x64/blender', ['blender','--window-geometry','60','30','1560','940']+args)\n"
open(RUN+"/blender-gui","w").write(wrap); os.chmod(RUN+"/blender-gui",0o755)
open(RUN+"/quit_blender.py","w").write("import bpy, time\ntime.sleep(2)\nbpy.ops.wm.quit_blender()\n")
pilot_runner="#!/bin/bash\nexport DISPLAY=:0\ncd "+GEN+"\necho '== SCENE PILOT RUN (attempt 3) - tarball Blender 4.0.2 + GUI context fix'\ndate\nBLENDER="+RUN+"/blender-gui ./generate.sh pilot\necho \"GENERATE_EXIT=$?\" | tee "+RUN+"/generate-exit.txt\nls -l pilot.mp4 timing-pilot.json\ntouch "+RUN+"/pilot-done.marker\nsleep 3600\n"
open(RUN+"/pilot_runner.sh","w").write(pilot_runner); os.chmod(RUN+"/pilot_runner.sh",0o755)
desktop_runner="#!/bin/bash\n"+SES+"\nmkdir -p "+RUN+"\nrm -f "+RUN+"/pilot-done.marker "+RUN+"/recording-done.marker\npgrep -f gnome-text-editor > "+RUN+"/editor-was-open.txt || echo 'editor absent at recording start' > "+RUN+"/editor-was-open.txt\ngdbus call --session --dest org.gnome.Shell.Screencast --object-path /org/gnome/Shell/Screencast --method org.gnome.Shell.Screencast.Screencast '"+RUN+"/screen-recording.webm' '{}' > "+RUN+"/screencast-start.log 2>&1\nsleep 10\ngnome-terminal --title 'SCENE PILOT RUN' -- bash -c \"bash "+RUN+"/pilot_runner.sh 2>&1 | tee "+RUN+"/runner.log; sleep 3600\" &\nfor i in $(seq 1 280); do [ -f "+RUN+"/pilot-done.marker ] && break; sleep 10; done\nsleep 6\nxdg-open "+GEN+"/pilot.mp4 >/dev/null 2>&1 &\nsleep 20\ngdbus call --session --dest org.gnome.Shell.Screencast --object-path /org/gnome/Shell/Screencast --method org.gnome.Shell.Screencast.StopScreencast > "+RUN+"/screencast-stop.log 2>&1\nsleep 3\ntouch "+RUN+"/recording-done.marker\n"
open(RUN+"/desktop_runner.sh","w").write(desktop_runner); os.chmod(RUN+"/desktop_runner.sh",0o755)
subprocess.Popen(["/usr/bin/nohup","bash",RUN+"/desktop_runner.sh"], stdout=open(RUN+"/desktop-runner.out","ab"), stderr=subprocess.STDOUT, start_new_session=True, env={**os.environ,"DISPLAY":":0","XDG_RUNTIME_DIR":"/run/user/1000","DBUS_SESSION_BUS_ADDRESS":"unix:path=/run/user/1000/bus"})
print("DESKTOP_RUNNER3_LAUNCHED", flush=True)
open(RUN+"/recstats.py","w").write("import subprocess, statistics\nfor n in (5,60,150,300):\n    r=subprocess.run(['ffmpeg','-v','error','-i','"+RUN+"/screen-recording.webm','-ss',str(n),'-vframes','1','-f','rawvideo','-pix_fmt','gray','-'],capture_output=True)\n    d=r.stdout; print('t',n,'bytes',len(d),'mean',round(sum(d)/max(len(d),1),2),'stdev',round(statistics.pstdev(d),2) if len(d)>1000 else 0)\n")

FRAMES=GEN+"/renders/pilot-run/pilot"
t_start=time.time(); last_frames=-1; last_change=time.time(); dead=False
while time.time()-t_start < 3300:
    time.sleep(30)
    if os.path.exists(RUN+"/recording-done.marker"): break
    nf=len(os.listdir(FRAMES)) if os.path.isdir(FRAMES) else 0
    alive,_=run("pgrep -f 'blender-4.0.2-linux-x64/blender' >/dev/null && echo 1 || echo 0",20)
    if nf!=last_frames: last_frames=nf; last_change=time.time()
    stall=time.time()-last_change
    hb(f"t+{int(time.time()-t_start)}s frames={nf} blender_alive={alive.strip()} stall={int(stall)}s marker={os.path.exists(RUN+'/pilot-done.marker')}")
    if time.time()-t_start>240 and nf==0 and alive.strip()=="0" and not os.path.exists(RUN+"/pilot-done.marker"):
        print("LIVENESS_ABORT: no blender process, zero frames after 4 min - chain is DEAD, not slow", flush=True); dead=True; break
    if nf>0 and stall>360 and alive.strip()=="0" and not os.path.exists(RUN+"/pilot-done.marker"):
        print("LIVENESS_ABORT: frames stalled 6 min and blender gone", flush=True); dead=True; break
print("WAITER_EXIT dead=",dead, flush=True)
print(run(f"ls -l {GEN}/pilot.mp4 {GEN}/timing-pilot.json {RUN}/screen-recording.webm 2>&1; cat {RUN}/generate-exit.txt 2>/dev/null; cat {GEN}/timing-pilot.json 2>/dev/null")[0], flush=True)
print("PILOT_PROBE", run(f"ffprobe -v error -show_entries stream=codec_name,width,height -show_entries format=duration,size -of default=nw=1 {GEN}/pilot.mp4 2>&1")[0], flush=True)
print("REC_PROBE", run(f"ffprobe -v error -show_entries stream=codec_name,width,height -show_entries format=duration,size -of default=nw=1 {RUN}/screen-recording.webm 2>&1")[0], flush=True)
print("REC_STATS", run("python3 ~/scene-pilot/run-pilot3/recstats.py",120)[0] if os.path.exists(RUN+"/recstats.py") else "no-recstats", flush=True)
print("RUNNER_LOG_TAIL", run(f"tail -20 {RUN}/runner.log 2>/dev/null")[0], flush=True)
print("[done] scene-pilot3")
