#!/usr/bin/env python3
import subprocess
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return f"ERR {e}"
print(run("grep -m6 -B2 -A6 'error:' ~/hollow-libs/rocsparse-build.log | head -80"))
print("[done] sparse-err")
