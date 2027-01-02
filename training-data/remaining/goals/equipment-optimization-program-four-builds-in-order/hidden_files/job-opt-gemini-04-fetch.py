import subprocess, os
GEN = "~/pullback-gemini-paste"
def run(c, t=30):
    try:
        r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t)
        return (r.stdout + r.stderr).strip()
    except Exception as e:
        return "ERR " + str(e)
print("SIZES:", run("cd %s && ls -la pullback-pilot.mp4 frames_pilot/frame_0121.png frames_pilot/frame_0168.png frames_pilot/frame_0216.png | awk '{print $5, $9}'" % GEN), flush=True)
p = subprocess.Popen(["python3", "-m", "http.server", "8902", "--bind", "0.0.0.0"],
                     cwd=GEN, stdout=open("/tmp/gemini-fetch.log", "wb"), stderr=subprocess.STDOUT, start_new_session=True)
print("FETCH_SERVER_PID", p.pid, "port 8902 root", GEN, flush=True)
print("LISTEN:", run("sleep 1; ss -tlnp 2>/dev/null | grep 8902 || echo not-listening"), flush=True)
print("[done] gemini-fetch-start")
