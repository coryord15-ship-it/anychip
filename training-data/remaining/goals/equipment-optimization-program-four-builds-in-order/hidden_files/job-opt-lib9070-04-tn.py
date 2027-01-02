#!/usr/bin/env python3
import subprocess, os
os.nice(10)
def run(cmd):
    r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60)
    return (r.stdout or "")+(r.stderr or "")
print(run("ls ~/hipblaslt-override/; echo ---; wc -c ~/hipblaslt-override/TN-EXTENSION.md; head -c 5500 ~/hipblaslt-override/TN-EXTENSION.md"), flush=True)
print("[done] opt-lib9070-04-tn", flush=True)
