#!/usr/bin/env python3
import subprocess
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return f"ERR {e}"
print("CACHE", run("grep -i 'TIDY' ~/miopen-gfx1010-build/CMakeCache.txt"))
print("LASTERR", run("awk '/Error 2/{n=NR} END{print n}' ~/hollow-libs/miopen-build.log; grep -n 'Error' ~/hollow-libs/miopen-build.log | tail -6; sed -n '2200,2262p' ~/hollow-libs/miopen-build.log | grep -B4 -A2 'Error\\|error:' | head -40"))
print("[done] err3")
