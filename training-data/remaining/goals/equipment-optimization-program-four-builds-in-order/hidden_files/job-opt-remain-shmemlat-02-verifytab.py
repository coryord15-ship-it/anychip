import subprocess
def run(c):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=120); return (r.stdout+r.stderr).strip()
print(run("curl -s http://127.0.0.1:8799/watch -o /tmp/w.html; grep -c 'SHMEM LATENCY' /tmp/w.html; grep -c 'SPARSELT DIAG' /tmp/w.html; grep -o 'tabOptShmemlat[^<]*<[^>]*>[^<]*' /tmp/w.html | head -3; echo ---OPT---; curl -s http://127.0.0.1:8799/opt/shmemlat | head -c 600; echo; echo ---SPARSELT-ROUTE---; curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8799/opt/sparselt; echo; tail -5 ~/joe-link/restart-waiter.log"))
print("[done] verifytab")
import time; print("HOLD",flush=True); time.sleep(20)
