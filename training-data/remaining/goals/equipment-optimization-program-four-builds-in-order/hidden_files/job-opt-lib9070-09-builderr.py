#!/usr/bin/env python3
import subprocess, os
os.nice(10)
def run(cmd):
    r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
    return (r.stdout or "")+(r.stderr or "")
print(run("grep -n -iE 'error|fatal' ~/hipblaslt-gfx1201-build.log | head -30"), flush=True)
print("=== CONTEXT ===", flush=True)
print(run("grep -n -B2 -A8 -m1 -iE 'error:' ~/hipblaslt-gfx1201-build.log | head -60"), flush=True)
print("[done] opt-lib9070-09-builderr", flush=True)
