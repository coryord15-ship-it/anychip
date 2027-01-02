#!/usr/bin/env python3
"""Survey A2b: find a python with torch+numpy+safetensors; if torch1201-venv
only lacks numpy/safetensors, pip-install them there (venv-local) and convert."""
import os, subprocess, time
os.nice(10)
HOME = "~"
D = f"{HOME}/survey/a2"
GGUF_F16 = f"{D}/Qwen2.5-3B-Instruct-F16.gguf"
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=1200, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"

VENVS = ["torch1201-venv", "venv-torch-build", "venv-torch57", "venv-torch62", "tensile-venv", "gpu-venv"]
good = None
for v in VENVS:
    py = f"{HOME}/{v}/bin/python"
    if not os.path.exists(py): continue
    rc, o = run(f"{py} -c \"import numpy, torch, safetensors; print('OK', torch.__version__)\" 2>&1 | tail -1")
    out(f"{v}: {o.strip()}")
    if o.strip().startswith("OK") and good is None:
        good = py
if not good:
    hb("pip install numpy+safetensors into torch1201-venv")
    py = f"{HOME}/torch1201-venv/bin/python"
    rc, o = run(f"{py} -m pip install numpy safetensors 2>&1 | tail -3", timeout=900)
    out(o[-900:])
    rc, o = run(f"{py} -c \"import numpy, torch, safetensors; print('OK', torch.__version__)\" 2>&1 | tail -1")
    out("after install: " + o.strip())
    if o.strip().startswith("OK"):
        good = py
if good:
    hb(f"converting with {good}")
    rc, o = run(f"cd {HOME}/src/llama.cpp && {good} convert_hf_to_gguf.py /mnt/nvme-stage/auth-models/Qwen2.5-3B-Instruct --outfile {GGUF_F16} --outtype f16 2>&1 | tail -6", timeout=1800)
    out(o[-1500:])
    out("F16 exists: " + str(os.path.exists(GGUF_F16)))
else:
    out("NO SUITABLE PYTHON FOUND")
out("A2B DONE")
