#!/usr/bin/env python3
import os, sys, subprocess, glob, shutil
os.nice(10)
def out(s=""): print(s, flush=True)
out(f"JOB_PYTHON executable={sys.executable} version={sys.version.split()[0]}")
try:
    import numpy
    out(f"JOB_PYTHON numpy OK {numpy.__version__}")
except Exception as e:
    out(f"JOB_PYTHON numpy MISSING ({e})")
cands=[]
for pat in ["/usr/bin/python3*", "/usr/local/bin/python3*", "~/*/bin/python3",
            "~/*/*/bin/python3", "~/miniconda3/bin/python*",
            "~/anaconda3/bin/python*", "/opt/*/bin/python3", "~/venv*/bin/python3"]:
    for p in glob.glob(pat):
        if p not in cands and os.access(p, os.X_OK): cands.append(p)
w=shutil.which("python3")
if w and w not in cands: cands.append(w)
out(f"candidates={cands}")
for c in sorted(set(cands)):
    try:
        r=subprocess.run([c,"-c","import numpy,sys; print('NUMPY_OK', sys.executable, numpy.__version__)"], capture_output=True, text=True, timeout=30)
        out(f"{c}: rc={r.returncode} {r.stdout.strip()} {r.stderr.strip()[:120]}")
    except Exception as e:
        out(f"{c}: ERR {e}")
out("JOB09 DONE")
