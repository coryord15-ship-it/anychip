#!/usr/bin/env python3
"""Survey B5: read the Dec 11 dat tooling (gap-probe small scripts) and probe
the four no-bias FP16 .dat files' Matching tables for the 1024x2048x2048 key,
to identify which file torch's TN call reads."""
import os, subprocess
os.nice(10)
HOME = "~"
def out(s=""): print(s, flush=True)
def run(cmd, timeout=300):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or "") + (r.stderr or "")
    except Exception as e:
        return f"ERR {e}"
for f in ["dat_probe.py", "dat_probe2.py", "find_home.py", "expect.py", "edit_one.py"]:
    out(f"===== {f}")
    out(run(f"cat {HOME}/joe-link/gap-probe/{f}")[:2600])
out("B5 DONE")
