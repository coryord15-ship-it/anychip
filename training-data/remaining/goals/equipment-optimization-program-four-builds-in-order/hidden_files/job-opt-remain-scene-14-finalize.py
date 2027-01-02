import subprocess, json, datetime
def run(c,t=60):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return "ERR "+str(e)
print("QTIP_FINAL", run("curl -s -m 8 http://127.0.0.1:8080/health; cat ~/qtip-2026/server.pid"))
SES="export DISPLAY=:0 XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus"
print("FIREFOX", run(SES+"; (nohup firefox http://127.0.0.1:8080 >/dev/null 2>&1 &); sleep 8; pgrep -af firefox | head -3"))
print("HTTP_SERVER_KILL (my temporary transfer server only)", run("pkill -f 'http.server 8899'; sleep 1; pgrep -af 'http.server' || echo transfer-server-gone"))
print("EDITOR_STILL_OPEN", run("pgrep -af gnome-text-editor || echo editor-not-found"))
JL="~/joe-link"
ph=json.load(open(JL+"/opt-scene-phases.json"))
ph["items"][5]["state"]="done"
ph["items"][5]["note"]="PILOT PASSED (attempt 3, Dec 14 ~10:31-10:38 PM): tarball Blender 4.0.2 GUI mode + context fix; 96/96 frames rendered in 9.5 s; SFX 2 s; ASSEMBLE 2 s; pilot.mp4 written (236,603 B, h264 960x540 24 fps + AAC, 4.000 s, GENERATE_EXIT=0). Timing total 429 s - pilot_render stage wall 425 s vs 9.5 s actual render: the difference was a modal OK dialog Cory found and clicked at his desk ~10:38 PM (see record's stall root-cause section). Deliberate Q-tip unload was flagged in the open at 10:30 PM before the targeted PID kill. Screencast verdict: BROKEN - the run-pilot3 webm (91,031 B) has no extractable frames / no duration; not a watchable recording (stated plainly, not papered over)."
ph["items"][6]["state"]="done"
ph["items"][6]["note"]="Q-tip RELOADED after the pilot (job 13): PID 1102002, exact improved spec (build-hip-mgr, stock UD Q4_K_M, -ngl 99, --n-cpu-moe 20, -c 131072, KV q8_0, HIP_VISIBLE_DEVICES=0, TENSILE_AUTO_GSU_ALGO=1, HIPBLASLT_TENSILE_LIBPATH=~/hipblaslt-override/library, stock hipBLASLt - Build 4 side library NOT used). Health OK, smoke 'Tokyo', speed check 39.4 t/s, network watch: no established server connections. LEFT UP. Firefox opened on the desktop to the chat UI at http://127.0.0.1:8080 (job 14)."
ph["items"][7]["state"]="done"
ph["items"][7]["note"]="record-render-grade-9070.md written (pilot sections). Proof clip + timing log delivered to the goal's files/ (pilot.mp4 md5 22351e52aebc03c6fa88f62ecb7bee40; timing-pilot.json md5 a15d16ed6ac22e0ca7f4041388aaa2de). The 4-cell grade does NOT start here - it waits for Cory to see the pilot and rule on the Eevee/OpenGL cell design."
ph["updated"]=datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
open(JL+"/opt-scene-phases.json","w").write(json.dumps(ph)+"\n")
print("PHASES_FLIPPED_PILOT_COMPLETE")
print("[done] scene-finalize")
