import subprocess, os, time
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip(), r.returncode
    except Exception as e: return "ERR "+str(e), -1
GEN="~/pullback-generator"
RUN="~/pullback-runs/rectest1"
os.makedirs(RUN, exist_ok=True)
SES="export DISPLAY=:0 XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus"
# fake status writer: animates the tracker for ~40 s (frame counter + ETA churn)
writer=f'''import json, time, os
p="{GEN}/status.json"; t0=time.time()
for i in range(1, 721):
    d={{"stage":"render","mode":"rectest","config":"stock","total_frames":720,"frame":i,
        "build_start_epoch":t0-95,"build_s":95.0,"render_start_epoch":t0,
        "last_frame_s":0.42,"avg_frame_s":0.45,"fps":2.2,
        "render_elapsed_s":round(i*0.05,1),"eta_s":round((720-i)*0.45,1),"beat":"B2 swarm","done":False}}
    tmp=p+".tmp"; json.dump(d, open(tmp,"w")); os.replace(tmp,p)
    time.sleep(0.055)
d["stage"]="render_done"; d["done"]=True
tmp=p+".tmp"; json.dump(d, open(tmp,"w")); os.replace(tmp,p)
'''
open(RUN+"/fake_status.py","w").write(writer)
test_runner=f'''#!/bin/bash
{SES}
cd {GEN}
gdbus call --session --dest org.gnome.Shell.Screencast --object-path /org/gnome/Shell/Screencast --method org.gnome.Shell.Screencast.StopScreencast >/dev/null 2>&1
nohup gnome-text-editor ~/Desktop/PULLBACK-PROMPT.txt >/dev/null 2>&1 &
sleep 2
nohup gnome-terminal --title "PULLBACK TRACKER" --zoom=1.7 -- python3 tracker.py status.json >/dev/null 2>&1 &
sleep 2
nohup python3 {RUN}/fake_status.py >/dev/null 2>&1 &
sleep 1
REC=$(gdbus call --session --dest org.gnome.Shell.Screencast --object-path /org/gnome/Shell/Screencast --method org.gnome.Shell.Screencast.Screencast "{RUN}/rectest.webm" "{{'draw-cursor': <true>, 'framerate': <uint32 15>}}" 2>&1)
echo "START1 $REC" > {RUN}/rectest.log
sleep 40
STOP=$(gdbus call --session --dest org.gnome.Shell.Screencast --object-path /org/gnome/Shell/Screencast --method org.gnome.Shell.Screencast.StopScreencast 2>&1)
echo "STOP1 $STOP" >> {RUN}/rectest.log
# wait for the file to settle (size stable 3 polls)
LAST=-1; STABLE=0
for i in $(seq 1 40); do
  SZ=$(stat -c %s {RUN}/rectest.webm 2>/dev/null || echo -1)
  if [ "$SZ" = "$LAST" ] && [ "$SZ" != "-1" ]; then STABLE=$((STABLE+1)); else STABLE=0; fi
  [ "$STABLE" -ge 3 ] && break
  LAST=$SZ; sleep 1
done
echo "SETTLED size=$LAST" >> {RUN}/rectest.log
touch {RUN}/rectest-done.marker
'''
open(RUN+"/test_runner.sh","w").write(test_runner); os.chmod(RUN+"/test_runner.sh",0o755)
subprocess.Popen(["/usr/bin/nohup","bash",RUN+"/test_runner.sh"], stdout=open(RUN+"/test-runner.out","ab"), stderr=subprocess.STDOUT, start_new_session=True, env={**os.environ,"DISPLAY":":0","XDG_RUNTIME_DIR":"/run/user/1000","DBUS_SESSION_BUS_ADDRESS":"unix:path=/run/user/1000/bus"})
print("RECTEST_LAUNCHED", flush=True)
deadline=time.time()+240; done=False
while time.time()<deadline:
    time.sleep(15)
    if os.path.exists(RUN+"/rectest-done.marker"): done=True; break
    print(f"[hb] waiting rectest t-{int(deadline-time.time())}s", flush=True)
print("RECTEST_DONE", done, flush=True)
print("LOG", run(f"cat {RUN}/rectest.log")[0], flush=True)
print("PROBE", run(f"ls -l {RUN}/rectest.webm; ffprobe -v error -show_entries format=duration,size -of default=nw=1 {RUN}/rectest.webm 2>&1")[0], flush=True)
print("DECODED_FRAMES", run(f"ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 {RUN}/rectest.webm 2>&1")[0], flush=True)
open(RUN+"/recstats.py","w").write("""import subprocess, statistics
for n in (5, 100, 300, 550):
    r=subprocess.run(['ffmpeg','-v','error','-i','"""+RUN+"""/rectest.webm','-vf',f"select='eq(n\\\\,{n})'",'-vframes','1','-f','rawvideo','-pix_fmt','gray','-'],capture_output=True)
    d=r.stdout
    if d: print('frame',n,'bytes',len(d),'MEAN',round(sum(d)/len(d),2),'STDEV',round(statistics.pstdev(d),2))
    else: print('frame',n,'NO-DATA')
""")
print("STATS", run(f"python3 {RUN}/recstats.py",180)[0], flush=True)
print("[done] pullback-rectest")
