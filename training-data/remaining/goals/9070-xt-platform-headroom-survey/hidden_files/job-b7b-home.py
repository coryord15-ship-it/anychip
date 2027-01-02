#!/usr/bin/env python3
"""Survey B7b: locate a msgpack-capable python, then run the home-file probe."""
import os, subprocess
os.nice(10)
HOME = "~"
def out(s=""): print(s, flush=True)
def run(cmd, timeout=600):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except Exception as e:
        return -1, f"ERR {e}"
for cand in ["python3", f"{HOME}/torch1201-venv/bin/python", "/usr/bin/python3"]:
    rc, o = run(f"{cand} -c 'import msgpack; print(\"msgpack OK\")' 2>&1")
    out(f"{cand}: rc={rc} {o.strip()[:80]}")
    if rc == 0:
        rc, o = run(f"{cand} /tmp/b7_probe.py 2>&1 | head -30", timeout=600)
        out(o[-2600:])
        break
else:
    rc, o = run(f"{HOME}/torch1201-venv/bin/pip install -q msgpack 2>&1 | tail -2; {HOME}/torch1201-venv/bin/python /tmp/b7_probe.py 2>&1 | head -30", timeout=900)
    out("installed msgpack into venv; probe:"); out(o[-2600:])
out("B7B DONE")
