#!/usr/bin/env python3
"""Sharper error pull: compiler-style 'error:' lines and make Error lines,
excluding Tensile spinner noise; plus the gfx-arch histogram."""
import subprocess

def run(cmd, timeout=120):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -99, f"HANG after {timeout}s"

rc, out = run("""cd ~/joe-link/gap-probe && echo ===ERRCOLON===; grep -a 'error:' build.log | grep -av 'Filtering' | head -8; echo ===MAKEERR===; grep -a 'Error [0-9]' build.log | head -8; echo ===GFXCOUNT===; grep -a -o 'gfx[0-9][0-9]*' build.log | sort | uniq -c; echo ===LAST20===; tail -20 build.log | grep -av '^\\s*$' | head -12""")
print(out, flush=True)
print("DONE_ERR_GREP2", flush=True)
