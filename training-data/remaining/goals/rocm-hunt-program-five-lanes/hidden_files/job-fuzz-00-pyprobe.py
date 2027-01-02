#!/usr/bin/env python3
import os, subprocess, sys
os.nice(10)
print("sys.executable", sys.executable, sys.version)
for cand in ["python3","~/gpu-venv/bin/python","~/hip-kernel/venv/bin/python","/usr/bin/python3"]:
    r=subprocess.run(f"{cand} -c 'import numpy,sys; print(sys.executable, numpy.__version__)'",shell=True,capture_output=True,text=True)
    print(cand, "rc", r.returncode, (r.stdout+r.stderr).strip()[:200])
r=subprocess.run("ls -d ~/*venv* ~/*/venv 2>/dev/null; ls ~",shell=True,capture_output=True,text=True)
print(r.stdout)
