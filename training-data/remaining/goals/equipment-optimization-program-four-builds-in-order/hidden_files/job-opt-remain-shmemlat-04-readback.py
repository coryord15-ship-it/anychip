import subprocess, sys
part = sys.argv[0]  # unused
def run(c):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=120); return (r.stdout+r.stderr).strip()
print(run("grep -E 'VERIFY|RESULT' ~/rocshmem-lat/bench1.log | head -95"))
print("[done] readback1")
import time; print("HOLD",flush=True); time.sleep(20)
