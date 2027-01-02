#!/usr/bin/env python3
import subprocess
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return f"ERR {e}"
print(run("grep -n 'Error [0-9]\\|error:' ~/hollow-libs/miopen-build.log | tail -15; echo ===; grep -B8 'Error 1' ~/hollow-libs/miopen-build.log | tail -30"))
print("[done] miopen-err2")
