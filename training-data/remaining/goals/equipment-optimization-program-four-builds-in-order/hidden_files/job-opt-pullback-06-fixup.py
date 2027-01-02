import subprocess, os, json, time, datetime
def run(c,t=180):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip(), r.returncode
    except Exception as e: return "ERR "+str(e), -1
GEN="~/pullback-generator"
# close the duplicate tracker windows (ours: pilot's + rectest's; Cory asked why there were two)
print("TRACKER_CLEANUP", run("pkill -f 'python3 tracker.py' ; sleep 1; pgrep -af tracker.py || echo trackers-closed")[0], flush=True)
os.chdir(GEN)
# complete the two stages generate.sh never reached (frames were already complete)
t0=time.time(); out,rc=run("python3 sfx.py pilot sfx-pilot.wav"); t1=time.time()
print("SFX", out, "rc", rc, flush=True)
out2,rc2=run("python3 assemble.py renders/pilot pullback-pilot.mp4 sfx-pilot.wav pilot stock"); t2=time.time()
print("ASSEMBLE", out2, "rc", rc2, flush=True)
# fold everything into timing-pilot.json, honestly labelled
d=json.load(open("timing-pilot.json"))
frag=json.load(open("renders/pilot/build_render_timing.json"))
d["blender"]=frag
br_dur=round(frag["build_s"]+frag["render_s"],2)
d["stages"]=[
 {"stage":"build_render","start_epoch":d["started_epoch"],"end_epoch":d["started_epoch"]+int(br_dur),"duration_s":br_dur,
  "note":"build 0.16s + render 7.44s (96 frames, per-frame times in blender.frame_times_s)"},
 {"stage":"sfx","start_epoch":int(t0),"end_epoch":int(t1),"duration_s":round(t1-t0,2)},
 {"stage":"assemble","start_epoch":int(t1),"end_epoch":int(t2),"duration_s":round(t2-t1,2)}]
d["finished_epoch"]=int(t2); d["total_s"]=d["finished_epoch"]-d["started_epoch"]
d["fixup_note"]=("generate.sh died under set -e when Blender 4.0.2 segfaulted on EXIT (GENERATE_EXIT=139) "
 "after 'RENDER DONE 96 frames' — all 96 frames were already saved and verified (content stats in the record). "
 "SFX + ASSEMBLE were completed in this follow-up job from those same frames. Fixes since applied: "
 "pb_build.py self-quit removed (wrapper quit only, the proven pattern); generate.sh now judges the "
 "render stage by its products (timing fragment + frames), not Blender's exit code.")
json.dump(d, open("timing-pilot.json","w"), indent=1)
print("TIMING_FINAL", json.dumps({k:d[k] for k in ("total_s","stages")}), flush=True)
print("MP4_PROBE", run("ffprobe -v error -show_entries stream=codec_name,width,height,r_frame_rate -show_entries format=duration,size -of default=nw=1 pullback-pilot.mp4 2>&1")[0], flush=True)
# phases: pilot item -> done with the split verdict; delivery item -> running
JL="~/joe-link"
ph=json.load(open(JL+"/opt-pullback-phases.json"))
ph["items"][2]["state"]="done"; ph["items"][2]["note"]="PILOT RENDER: PASS — 96/96 frames, build 0.16s, render 7.44s, frames verified real content (mean 47->79 across the beat). Assembly completed in a follow-up job after Blender's exit segfault (see record). RECORDING: FAIL — GNOME Shell Screencast produced a 1-frame stub (93 KB, no duration) on the pilot AND on a controlled 40 s test with an animated tracker: the Shell recorder is broken for long recordings on this box. Full run stays gated until the recording leg works (Mutter ScreenCast/PipeWire route). TRACKER: works — but two windows got launched across pilot+rectest; one launch per run from here, duplicates closed."
ph["items"][3]["state"]="running"; ph["items"][3]["note"]="Delivering pullback-pilot.mp4 + timing-pilot.json to the goal files/ now."
ph["updated"]=datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
open(JL+"/opt-pullback-phases.json","w").write(json.dumps(ph)+"\n")
print("PHASES_UPDATED", flush=True)
# temporary fetch server for the VM (killed by a later job)
subprocess.Popen(["python3","-m","http.server","8899","--bind","<tailscale-ip>","--directory",GEN],
                 stdout=open("/tmp/pb-http.log","ab"), stderr=subprocess.STDOUT, start_new_session=True)
time.sleep(2)
print("FETCH_SERVER", run("curl -s -m 5 -o /dev/null -w '%{http_code}' http://<tailscale-ip>:8899/timing-pilot.json")[0], flush=True)
print("[done] pullback-fixup")
