#!/usr/bin/env python3
import subprocess
def run(c,t=600):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return f"ERR {e}"
print("LDD", run("ldd ~/hollow-libs/grade-rocsparse/sparse | grep -i -E 'sparse|rocblas'"))
print("BT", run("cd ~/hollow-libs/grade-rocsparse && gdb -batch -ex run -ex bt --args ./sparse 1 5700 run1 2>&1 | tail -25", t=600))
print("[done] sparse-gdb")
