#!/usr/bin/env python3
import subprocess
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return f"ERR {e}"
print(run("sed -n '1679,2262p' ~/hollow-libs/miopen-build.log | grep -n 'Error\\|error:' | head -20"))
print("[done] err4")
