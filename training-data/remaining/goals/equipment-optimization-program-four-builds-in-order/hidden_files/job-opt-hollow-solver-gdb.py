#!/usr/bin/env python3
import subprocess
def run(c,t=600):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return f"ERR {e}"
print("HEAD", run("head -30 ~/hollow-libs/grade-hipsolver/solver.cpp"))
print("LDD", run("ldd ~/hollow-libs/grade-hipsolver/solver | grep -i -E 'solver|blas|sparse'"))
print("MKDIR_RUN", run("mkdir -p ~/hollow-libs/grade-hipsolver/run1; cd ~/hollow-libs/grade-hipsolver && timeout 120 ./solver 1 5700 run1; echo rc=$?"))
print("BT", run("cd ~/hollow-libs/grade-hipsolver && gdb -batch -ex run -ex bt --args ./solver 1 5700 run1 2>&1 | tail -20", t=600))
print("[done] solver-gdb")
