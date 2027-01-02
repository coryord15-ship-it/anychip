#!/usr/bin/env python3
"""Pull the real compiler error out of the fix6 client build.log."""
import subprocess

def run(cmd, timeout=120):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -99, f"HANG after {timeout}s"

rc, out = run("""cd ~/joe-link/gap-probe && grep -n -i 'error' client-build/../build.log 2>/dev/null | head -20; echo ---ALT---; grep -n -i 'error' build.log 2>/dev/null | head -20; echo ---GFX1170---; grep -c 'gfx1170' build.log 2>/dev/null; grep -o 'gfx[0-9]*' build.log 2>/dev/null | sort | uniq -c | head""")
print(out, flush=True)
print("DONE_ERR_GREP", flush=True)
