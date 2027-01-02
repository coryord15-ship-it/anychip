import subprocess
def run(c,t=120):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
print("=== cli2.err (full, last 6000 chars) ==="); print(run("tail -c 6000 ~/champion-profile/cli2.err"))
print("=== cli2.out tail ==="); print(run("tail -c 600 ~/champion-profile/cli2.out"))
print("[done] readback")
import time; print("HOLD",flush=True); time.sleep(15)
