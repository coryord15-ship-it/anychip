#!/usr/bin/env python3
import os, subprocess, time
os.nice(10)
def out(s=""): print(s, flush=True)
STAGE="/mnt/nvme-stage/model-staging"
for n in sorted(os.listdir(STAGE)):
    p=os.path.join(STAGE,n)
    try: out(f"{n}  {os.path.getsize(p)} B  mtime={time.strftime('%H:%M:%S', time.localtime(os.path.getmtime(p)))}")
    except Exception as e: out(f"{n} ERR {e}")
r=subprocess.run(["bash","-c","ps aux | grep -E 'static-run|resume-download' | grep -v grep"], capture_output=True, text=True)
out("PROCS:"); out(r.stdout or "(none)")
out("JOB12 DONE")
