import subprocess, os
os.nice(10)
def run(cmd, timeout=120):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip()
print(run("grep -n -i -m 30 'error\\|fatal\\|failed\\|could not' ~/hipdnn-configure.log | head -40"))
print("=== TAIL ===")
print(run("tail -30 ~/hipdnn-configure.log"))
print("[done] cfgerr")
import time; print("HOLD", flush=True); time.sleep(15)
