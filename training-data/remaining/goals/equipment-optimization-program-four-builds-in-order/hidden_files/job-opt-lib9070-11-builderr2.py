#!/usr/bin/env python3
import subprocess, os
os.nice(10)
def run(cmd):
    r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
    return (r.stdout or "")+(r.stderr or "")
print(run("grep -n 'Error' ~/hipblaslt-gfx1201-build.log | tail -15"), flush=True)
print(run("awk 'NR>120' ~/hipblaslt-gfx1201-build.log | grep -n -iE 'error|not found|no module' | head -20"), flush=True)
print("[done] opt-lib9070-11-builderr2", flush=True)
