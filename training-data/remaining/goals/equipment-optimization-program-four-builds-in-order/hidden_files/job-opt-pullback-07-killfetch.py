import subprocess, json, datetime
def run(c,t=30):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return "ERR "+str(e)
print("KILL_FETCH", run("pkill -f 'http.server 8899'; sleep 1; pgrep -af 'http.server 8899' || echo fetch-server-dead"), flush=True)
JL="~/joe-link"
ph=json.load(open(JL+"/opt-pullback-phases.json"))
ph["items"][3]["state"]="done"; ph["items"][3]["note"]="DELIVERED: pullback-pilot.mp4 (960x540, 24 fps, 4.000 s, H.264+AAC, 1,933,739 bytes — size verified identical after transfer) + timing-pilot.json in the goal files/."
ph["updated"]=datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
open(JL+"/opt-pullback-phases.json","w").write(json.dumps(ph)+"\n")
print("PHASES_UPDATED", flush=True)
print("[done] pullback-killfetch")
