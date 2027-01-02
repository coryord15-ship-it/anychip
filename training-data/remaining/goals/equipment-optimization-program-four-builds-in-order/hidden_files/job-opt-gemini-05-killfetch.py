import subprocess
def run(c, t=30):
    try:
        r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t)
        return (r.stdout + r.stderr).strip()
    except Exception as e:
        return "ERR " + str(e)
print("KILL_FETCH", run("pkill -f 'http.server 8902'; sleep 1; pgrep -af 'http.server 8902' || echo fetch-server-dead"), flush=True)
print("[done] gemini-killfetch")
