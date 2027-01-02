#!/usr/bin/env python3
"""Hunt Step 0 diag: why does _hunt_data return empty phases?"""
import glob, json, os, urllib.request
os.nice(10)
def out(s=""): print(s, flush=True)

for f in sorted(glob.glob("~/joe-link/hunt-*-phases.json")):
    out(f"{f} size={os.path.getsize(f)}")
    try:
        d = json.load(open(f))
        out(f"  items={len(d.get('items', []))} headline={len(d.get('headline',''))} chars")
    except Exception as e:
        out(f"  JSON LOAD FAIL: {e!r}")
try:
    out(open("~/joe-link/hunt_restart.log").read()[-800:])
except Exception as e:
    out(f"no restart log: {e!r}")
try:
    with urllib.request.urlopen("http://127.0.0.1:8799/hunt/plan", timeout=10) as r:
        body = r.read().decode()
    out("LOCAL /hunt/plan first 300: " + body[:300])
except Exception as e:
    out(f"local fetch fail: {e!r}")
out("DIAG DONE")
