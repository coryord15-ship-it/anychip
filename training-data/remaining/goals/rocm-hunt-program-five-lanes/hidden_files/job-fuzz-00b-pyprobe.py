#!/usr/bin/env python3
import subprocess, sys
print("JOBPY", sys.executable)
for cand in ["~/gpu-venv/bin/python","~/tensile-venv/bin/python","~/torch1201-venv/bin/python","~/venv-torch62/bin/python"]:
    r=subprocess.run(f"{cand} -c 'import numpy; print(numpy.__version__)'",shell=True,capture_output=True,text=True)
    print("CAND", cand, r.returncode, (r.stdout+r.stderr).strip()[:120])
