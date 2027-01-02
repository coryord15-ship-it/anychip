#!/usr/bin/env python3
import subprocess
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return f"ERR {e}"
print(run("grep -rn 'TIDY' ~/src/rocm-libraries/projects/miopen/CMakeLists.txt | head -10; cd ~/miopen-gfx1010-build && make help | grep -iE 'tidy|_db$|find_db|miopen_db' | head -20"))
print("[done] tidy")
