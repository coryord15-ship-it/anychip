#!/usr/bin/env python3
import os
os.nice(10)
STAGE="/mnt/nvme-stage/model-staging"
PARTDIR=os.path.join(STAGE,"parts")
EXPECTED=36007915296
tot=0
for i in range(8):
    p=os.path.join(PARTDIR,f"part{i:02d}")
    try: s=os.path.getsize(p)
    except Exception: s=-1
    print(f"part{i:02d} {s}", flush=True)
    if s>0: tot+=s
print(f"PARTS_TOTAL {tot} EXPECTED {EXPECTED} REMAINING {EXPECTED-tot} PCT {tot/EXPECTED*100:.2f}", flush=True)
try:
    fs=os.path.getsize(os.path.join(STAGE,"Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf"))
    print(f"FINAL_PATH_SIZE {fs}", flush=True)
except Exception as e:
    print(f"FINAL_PATH_SIZE none ({e})", flush=True)
print("JOB06 DONE", flush=True)
