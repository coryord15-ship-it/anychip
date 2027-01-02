import subprocess
def run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
print(run("cd ~ && (setsid nohup python3 -m http.server 8899 --bind 0.0.0.0 >/tmp/http8899.log 2>&1 &) ; sleep 2; ss -tlnp 2>/dev/null | grep 8899; curl -s -o /dev/null -w 'local_http=%{http_code} bytes=%{size_download}' --max-time 10 http://127.0.0.1:8899/gfx1310-rocblas.bundle")[:400], flush=True)
print("DONE_SERVE2", flush=True)
