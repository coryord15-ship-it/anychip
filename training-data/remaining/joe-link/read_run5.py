# read_run5.py -- print only the summary lines from the
# run-5 job's stored output (its full output is ~1.5 MB of
# sample lists; the summary lines scrolled out of the tail).
import glob
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
JOB = "20261128-210919-crsm-v2-resident-vs-evicted-run5"
base = os.path.join(r"D:\Dropbox\Dropbox\joe-link\jobs", JOB)
print("job dir exists:", os.path.isdir(base), flush=True)
cands = glob.glob(os.path.join(base, "*"))
print("files:", [os.path.basename(c) for c in cands], flush=True)
KEYS = ("audit", "RATIO", "RESIDENT", "EVICTED", "GATE",
        "sanity", "wall")
for path in cands:
    if not os.path.isfile(path):
        continue
    if os.path.getsize(path) < 100:
        continue
    try:
        with open(path, "r", errors="replace") as f:
            lines = f.read().splitlines()
    except OSError:
        continue
    hits = [ln for ln in lines
            if any(k in ln for k in KEYS)
            and len(ln) < 400]
    if hits:
        print(f"--- {os.path.basename(path)} ---", flush=True)
        for ln in hits:
            print(ln, flush=True)
print("READ DONE", flush=True)
