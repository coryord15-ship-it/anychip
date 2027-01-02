#!/usr/bin/env python3
"""L1 probe 1: torch for gfx1010 via the last official ROCm 5.7 wheel.
Needs Python 3.11 (5.7-era wheels predate 3.12). Separate venv ~/venv-torch57.
Gate: import torch, find the gfx1010 device, FP16 matmul correct vs CPU."""
import subprocess
import sys

HOME = "~"
VENV = f"{HOME}/venv-torch57"


def run(c, t=1800, env=None):
    print(f"$ {c}", flush=True)
    p = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t, env=env)
    out = (p.stdout + p.stderr).strip()
    print(out[-3000:], flush=True)
    return p.returncode, out


# 1. Python 3.11 by apt, else by uv standalone
rc, _ = run("python3.11 --version")
if rc != 0:
    run("sudo -n apt-get install -y python3.11 python3.11-venv 2>&1 | tail -3")
    rc, _ = run("python3.11 --version")
if rc != 0:
    run(f"{HOME}/gpu-venv/bin/pip install -q uv 2>&1 | tail -2")
    run(f"{HOME}/gpu-venv/bin/uv python install 3.11 2>&1 | tail -2")
    rc, out = run(f"{HOME}/gpu-venv/bin/uv python find 3.11")
    py311 = out.strip().splitlines()[-1] if rc == 0 else ""
else:
    py311 = "python3.11"
print("PY311:", py311, flush=True)
if not py311:
    print("VERDICT: BLOCKED - no python3.11 route")
    sys.exit(0)

# 2. venv + torch rocm5.7 wheel
run(f"{py311} -m venv {VENV} 2>&1 | tail -2 || {HOME}/gpu-venv/bin/uv venv --python 3.11 {VENV} 2>&1 | tail -2")
rc, _ = run(f"{VENV}/bin/pip install -q --upgrade pip 2>&1 | tail -1", t=300)
rc, out = run(f"{VENV}/bin/pip install torch --index-url https://download.pytorch.org/whl/rocm5.7 2>&1 | tail -4", t=3600)
if rc != 0:
    print("VERDICT: FAIL - torch rocm5.7 wheel install failed")
    sys.exit(0)

# 3. device test: enumerate, find gfx1010, FP16 matmul vs CPU
test = '''
import torch
print("torch", torch.__version__, "hip", torch.version.hip)
print("available", torch.cuda.is_available(), "count", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(i, p.name, getattr(p, "gcnArchName", "?"))
    a = torch.randn(512, 512, device=f"cuda:{i}", dtype=torch.float16)
    b = torch.randn(512, 512, device=f"cuda:{i}", dtype=torch.float16)
    c = (a @ b).float().cpu()
    ref = (a.float().cpu() @ b.float().cpu())
    err = (c - ref).abs().max().item()
    print("  matmul max err vs cpu:", err, "PASS" if err < 2.0 else "FAIL")
'''
with open("/tmp/t57test.py", "w") as f:
    f.write(test)
run(f"{VENV}/bin/python /tmp/t57test.py", t=600)
print("DONE")
