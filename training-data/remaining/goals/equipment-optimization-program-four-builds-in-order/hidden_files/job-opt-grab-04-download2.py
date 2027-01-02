#!/usr/bin/env python3
import os, subprocess, time, sys, threading
os.nice(10)
def out(s=""): print(s, flush=True)
STAGE="/mnt/nvme-stage/model-staging"
FNAME="Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf"
PATH=os.path.join(STAGE, FNAME)
URL="https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf"
EXPECTED=36007915296
os.makedirs(STAGE, exist_ok=True)
def sz(p=PATH):
    try: return os.path.getsize(p)
    except: return 0
out(f"start size={sz()} expected={EXPECTED} aria2c={subprocess.run('which aria2c',shell=True,capture_output=True,text=True).stdout.strip()}")
if sz()>=EXPECTED:
    out("ALREADY COMPLETE"); out("JOB04 DONE"); sys.exit(0)
# parallel range downloader, 8 workers, resumable parts
N=8
PARTDIR=os.path.join(STAGE,"parts")
os.makedirs(PARTDIR, exist_ok=True)
chunk=(EXPECTED+N-1)//N
stop_flag=False
def worker(i):
    start=i*chunk; end=min(EXPECTED, start+chunk)-1; want=end-start+1
    part=os.path.join(PARTDIR, f"part{i:02d}")
    while not stop_flag:
        have=sz(part)
        if have>=want: return
        if have>want:
            with open(part,"r+b") as f: f.truncate(want)
            return
        # append range have..
        with open(part,"ab") as fh:
            r=subprocess.run(["curl","-s","-L","-r",f"{start+have}-{end}",URL], stdout=fh, stderr=subprocess.PIPE)
        # loop re-checks; small pause if no progress
        if sz(part)<=have: time.sleep(5)
threads=[threading.Thread(target=worker,args=(i,),daemon=True) for i in range(N)]
t0=time.time()
for t in threads: t.start()
last_tot=0
while True:
    time.sleep(30)
    tot=sum(sz(os.path.join(PARTDIR,f"part{i:02d}")) for i in range(N))
    elapsed=int(time.time()-t0)
    out(f"[hb] elapsed={elapsed}s parts_total={tot} ({tot/EXPECTED*100:.2f}%) rate_last30={(tot-last_tot)/30/1e6:.2f} MB/s alive={sum(1 for t in threads if t.is_alive())}")
    last_tot=tot
    if tot>=EXPECTED: break
    if not any(t.is_alive() for t in threads):
        out("ALL WORKERS EXITED but incomplete - job ends, rerun resumes"); break
    if elapsed>6600:
        out("TIME BUDGET reached - job ends, rerun resumes parts"); stop_flag=True; break
tot=sum(sz(os.path.join(PARTDIR,f"part{i:02d}")) for i in range(N))
out(f"PARTS total={tot} expected={EXPECTED}")
if tot>=EXPECTED:
    out("ASSEMBLING final file from parts...")
    with open(PATH,"wb") as outf:
        for i in range(N):
            with open(os.path.join(PARTDIR,f"part{i:02d}"),"rb") as pf:
                while True:
                    b=pf.read(8*1024*1024)
                    if not b: break
                    outf.write(b)
            out(f"[hb] assembled part {i}")
    out(f"FINAL size={sz()} complete={sz()==EXPECTED}")
out("JOB04 DONE")
