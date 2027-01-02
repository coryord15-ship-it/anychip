import subprocess
def run(cmd, timeout=30):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
print(run("pkill -f 'http.server 8899' 2>/dev/null; cd ~ && setsid nohup python3 -m http.server 8899 --bind 0.0.0.0 > /tmp/http8899.log 2>&1 & sleep 1; curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8899/gfx1310-rocblas.bundle")[:200], flush=True)
print("DONE_SERVE_TEST", flush=True)
