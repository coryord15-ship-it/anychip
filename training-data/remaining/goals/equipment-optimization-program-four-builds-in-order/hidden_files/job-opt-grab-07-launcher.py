#!/usr/bin/env python3
import os, subprocess, sys, time
os.nice(10)
def out(s=""): print(s, flush=True)
STAGE="/mnt/nvme-stage/model-staging"
SCRIPT=os.path.join(STAGE,"resume-download.py")
LOG=os.path.join(STAGE,"download-resume.log")
DL = r'''
#!/usr/bin/env python3
import os, subprocess, time, threading
os.nice(10)
STAGE="/mnt/nvme-stage/model-staging"
URL="https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf"
EXPECTED=36007915296
N=8
PARTDIR=os.path.join(STAGE,"parts")
chunk=(EXPECTED+N-1)//N
LOG=os.path.join(STAGE,"download-resume.log")
def log(s):
    try:
        with open(LOG,"a") as f: f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {s}\n")
    except Exception: pass
def sz(p):
    try: return os.path.getsize(p)
    except Exception: return 0
def worker(i):
    start=i*chunk; end=min(EXPECTED, start+chunk)-1; want=end-start+1
    part=os.path.join(PARTDIR, f"part{i:02d}")
    while True:
        have=sz(part)
        if have>=want:
            if have>want:
                with open(part,"r+b") as f: f.truncate(want)
                log(f"part{i:02d} truncated to {want}")
            log(f"part{i:02d} complete size={want}")
            return
        with open(part,"ab") as fh:
            subprocess.run(["curl","-s","-L","--retry","3","-r",f"{start+have}-{end}",URL], stdout=fh, stderr=subprocess.DEVNULL)
        if sz(part)<=have: time.sleep(5)
log("RESUME START")
threads=[threading.Thread(target=worker,args=(i,)) for i in range(N)]
for t in threads: t.start()
while any(t.is_alive() for t in threads):
    time.sleep(30)
    tot=sum(sz(os.path.join(PARTDIR,f"part{i:02d}")) for i in range(N))
    log(f"progress parts_total={tot} pct={tot/EXPECTED*100:.2f} remaining={EXPECTED-tot}")
for t in threads: t.join()
tot=sum(sz(os.path.join(PARTDIR,f"part{i:02d}")) for i in range(N))
log(f"FINISHED parts_total={tot} expected={EXPECTED} complete={tot==EXPECTED}")
'''
with open(SCRIPT,"w") as f: f.write(DL)
with open(LOG,"a") as f: f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} launcher job writing script + starting detached downloader\n")
p=subprocess.Popen(["python3",SCRIPT], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, start_new_session=True, cwd=STAGE)
out(f"DETACHED downloader started pid={p.pid} script={SCRIPT} log={LOG}")
time.sleep(3)
out(f"poll alive={p.poll() is None}")
out("JOB07 DONE")
