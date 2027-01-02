#!/usr/bin/env python3
import os, subprocess, time, sys
os.nice(10); os.environ.setdefault("OMP_NUM_THREADS","8")
def out(s=""): print(s, flush=True)
STAGE="/mnt/nvme-stage/model-staging"
FNAME="Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf"
PATH=os.path.join(STAGE, FNAME)
URL="https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf"
EXPECTED=36007915296
os.makedirs(STAGE, exist_ok=True)
def sz():
    try: return os.path.getsize(PATH)
    except: return 0
out(f"STAGE={STAGE} start_size={sz()} expected={EXPECTED}")
if sz()>=EXPECTED:
    out("ALREADY COMPLETE"); out("JOB03 DONE"); sys.exit(0)
# launch curl resumable
proc=subprocess.Popen(["curl","-L","-C","-","--retry","5","--retry-delay","10","-o",PATH,URL], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
start=time.time()
last=sz()
while True:
    time.sleep(30)
    cur=sz()
    rate=(cur-last)/30 if cur>=last else 0
    last=cur
    elapsed=int(time.time()-start)
    out(f"[hb] elapsed={elapsed}s size={cur} ({cur/EXPECTED*100:.2f}%) rate_last30={rate/1e6:.2f} MB/s poll_rc={proc.poll()}")
    if proc.poll() is not None:
        out(f"curl exited rc={proc.returncode}")
        break
    if elapsed>6600:
        out("TIME BUDGET: terminating curl cleanly for resume in next job")
        proc.terminate()
        try: proc.wait(timeout=15)
        except: proc.kill()
        break
out(f"END size={sz()} expected={EXPECTED} complete={sz()==EXPECTED}")
out("JOB03 DONE")
