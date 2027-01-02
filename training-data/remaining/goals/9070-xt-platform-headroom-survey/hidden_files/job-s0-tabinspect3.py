#!/usr/bin/env python3
"""Survey S0e: exact HTML/JS segments for the tab patch. Read-only."""
import subprocess
def out(s=""): print(s, flush=True)
def run(cmd, timeout=60):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return "TIMEOUT"
F = "~/joe-link/joe-link-linux.py"
out("=== 888-920 ===")
out(run(f"sed -n '888,920p' {F}"))
out("=== 1034,1056 ===")
out(run(f"sed -n '1034,1056p' {F}"))
out("TABINSPECT3 DONE")
