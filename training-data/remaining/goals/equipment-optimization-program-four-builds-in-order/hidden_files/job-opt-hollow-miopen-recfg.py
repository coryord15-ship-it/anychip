#!/usr/bin/env python3
import subprocess
def run(c,t=1200):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return r.returncode,(r.stdout+r.stderr).strip()
    except Exception as e: return -9,f"ERR {e}"
rc,o=run("cmake -S ~/src/rocm-libraries/projects/miopen -B ~/miopen-gfx1010-build -DCLANG_TIDY_EXE=/bin/true 2>&1 | tail -3; grep -i 'CLANG_TIDY' ~/miopen-gfx1010-build/CMakeCache.txt | head -3")
print(o[-1200:])
print("[done] miopen-recfg")
