import subprocess, os, json, time
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip(), r.returncode
    except Exception as e: return "ERR "+str(e), -1
# --- flip scene phases on box: tab done, blender done, transfer done, fluid probe running ---
JL="~/joe-link"
ph=json.load(open(JL+"/opt-scene-phases.json"))
ph["items"][0]["state"]="done"; ph["items"][0]["note"]="Tab live Dec 14 (job 01 patch: SCENE PILOT added alongside Q-TIP 2026 TESTS, all 18 pre-existing phases byte-unchanged; verified /watch shows SCENE PILOT + Q-TIP 2026 TESTS, /opt/scene serves phases)."
ph["items"][2]["state"]="done"; ph["items"][2]["note"]="Blender 4.0.2+dfsg-1ubuntu8 installed via apt Dec 14 (job 02); blender --version runs: Blender 4.0.2."
ph["items"][3]["state"]="done"; ph["items"][3]["note"]="Package transferred to ~/scene-pilot/robin-hood-generator (job 02): all 7 files md5-verified against the workspace package (generate.sh, rh_build.py, assemble.py, sfx.py, probe_fluid.py, README.md, GRADE-NOTE.md)."
ph["items"][4]["state"]="running"; ph["items"][4]["note"]="probe_fluid.py bake running on the box build (job 03)."
ph["updated"]="2026-12-14T22:05:00"
open(JL+"/opt-scene-phases.json","w").write(json.dumps(ph)+"\n")
print("PHASES_FLIPPED")
# --- prompt file on Desktop (Cory's order: prompt open on screen first in the recording) ---
PROMPT="""THE PROMPT \u2014 what the AI was asked to create
=============================================

Create a short animated 3D scene, Robin Hood / William Tell style,
built entirely from a script on this PC: scene build -> physics sims
computed here -> render -> synthesized sound -> assembled mp4.

The pilot (tonight's proof run) is just the archer drawing his bow:
96 frames, 4 seconds.

THE SCENE (9 shots) \u2014 the plain-words shot list the scene was built from
(verbatim from the generator package README):

1. She places the glass apple on her head \u2014 brave, chin up, smile that
   doesn't reach her eyes. 2. Camera pulls way back across the clearing to
   the archer nocking an arrow \u2014 calm, focused, one squint. 3. The draw;
   push-in to the arrowhead; a twinkle glints off the tip. 4. Release \u2014
   arrow-cam chase. 5. Her face: swallow, eyes widening, held breath.
   6. Slow-motion impact: the glass apple shatters (sim), her flinch, then
   relief. 7. Finale reveal: the arrow carried on through the screen
   slot behind her and severed the rope holding the tilted crucible.
   8. The pot tips; molten metal pours down the channel (fluid sim).
   9. The mold fills letter by letter \u2014 SYOPHYTE in glowing cast metal,
   cooling as the end card holds.

Simulations (computed on this machine):
- The glass apple is cell-fractured (16 shards) and the rigid-body sim
  is computed here (Bullet physics).
- The molten-metal pour is a real Mantaflow liquid sim, baked here.

One command runs the whole thing:  ./generate.sh pilot
"""
desk="~/Desktop"; os.makedirs(desk, exist_ok=True)
open(desk+"/SCENE-PROMPT.txt","w").write(PROMPT)
print("PROMPT_WROTE", desk+"/SCENE-PROMPT.txt", os.path.getsize(desk+"/SCENE-PROMPT.txt"))
# --- desktop / capture recon ---
print("EDITORS", run("which gedit gnome-text-editor code firefox; ls /usr/bin/*text-editor* 2>/dev/null")[0])
print("XRECON", run("DISPLAY=:0 xdpyinfo 2>&1 | head -5; DISPLAY=:0 xwininfo -root 2>&1 | head -5")[0])
out,rc=run("DISPLAY=:0 ffmpeg -y -hide_banner -loglevel error -f x11grab -video_size 640x360 -i :0 -t 3 ~/scene-pilot/x11grab-test.mp4 2>&1; ls -l ~/scene-pilot/x11grab-test.mp4; ffprobe -v error -show_entries stream=codec_name,width,height -show_entries format=duration -of default=nw=1 ~/scene-pilot/x11grab-test.mp4",t=60)
print("X11GRAB_TEST rc",rc); print(out)
print("QTIP", run("curl -s -m 10 http://127.0.0.1:8080/health; pgrep -af llama-server | head -3")[0])
# --- fluid probe ---
GEN="~/scene-pilot/robin-hood-generator"
print("FLUID_PROBE_START", flush=True)
t0=time.time()
try:
    r=subprocess.run("blender -b --python probe_fluid.py -- bake 2>&1 | tee ~/scene-pilot/fluid-probe.log", shell=True, capture_output=True, text=True, timeout=1500, cwd=GEN)
    tail=r.stdout[-3500:]; rc=r.returncode
except Exception as e:
    tail="ERR "+str(e); rc=-1
print("FLUID_PROBE_RC", rc, "WALL_S", round(time.time()-t0,1))
print(tail)
print("[done] scene-fluidprobe")
