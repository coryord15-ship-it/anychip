#!/usr/bin/env python3
import os, time
os.nice(10)
def out(s=""): print(s, flush=True)
STAGE="/mnt/nvme-stage/model-staging"
PARTDIR=os.path.join(STAGE,"parts")
PATH=os.path.join(STAGE,"Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf")
EXPECTED=36007915296
N=8
chunk=(EXPECTED+N-1)//N
# sanity: every part at its exact expected size before assembling
tot=0
for i in range(N):
    want=min(EXPECTED,(i+1)*chunk)-i*chunk
    s=os.path.getsize(os.path.join(PARTDIR,f"part{i:02d}"))
    out(f"part{i:02d} size={s} want={want} ok={s==want}")
    if s!=want:
        out("ASSEMBLE ABORTED - part size mismatch"); out("JOB08 DONE"); raise SystemExit(1)
    tot+=s
out(f"parts_total={tot} expected={EXPECTED} match={tot==EXPECTED}")
t0=time.time()
with open(PATH,"wb") as outf:
    for i in range(N):
        with open(os.path.join(PARTDIR,f"part{i:02d}"),"rb") as pf:
            while True:
                b=pf.read(16*1024*1024)
                if not b: break
                outf.write(b)
        out(f"[hb] assembled part {i} elapsed={int(time.time()-t0)}s")
    outf.flush(); os.fsync(outf.fileno())
final=os.path.getsize(PATH)
out(f"FINAL size={final} expected={EXPECTED} exact_match={final==EXPECTED}")
out("JOB08 DONE")
