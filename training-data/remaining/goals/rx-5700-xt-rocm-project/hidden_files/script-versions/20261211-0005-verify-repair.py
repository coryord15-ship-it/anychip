#!/usr/bin/env python3
"""Repair the verification compares:
1. numpy is missing from system python3 -> install into pylibs.
2. C_ref5700.bin missing everywhere -> run ref5700 once with full
   output to see why, then all shapes if it works.
3. Run all compares (CPU float64 anchor gates; 5700 ref when present).
"""
import subprocess, os, glob, re

WORK = "~/joe-link/gap-probe"
PYLIBS = os.path.join(WORK, "pylibs")

def run(cmd, timeout=600, cwd=WORK, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -99, f"HANG after {timeout}s"

rc, out = run("python3 -m pip install --target " + PYLIBS + " numpy 2>&1 | tail -2", 600)
print(out, flush=True)
rc, out = run("python3 -c 'import numpy; print(\"numpy ok\", numpy.__version__)'", 60,
              extra_env={"PYTHONPATH": PYLIBS})
print(out, flush=True)

VDIR = os.path.join(WORK, "verify")
# single-shape ref5700 diagnosis, full output
d0 = os.path.join(VDIR, "M128_N2048")
rc, out = run(f"./ref5700 128 2048 2048 gfx1010 {d0}", 300)
print("REF5700 single rc=", rc, flush=True)
print(out, flush=True)
print("ref bin exists:", os.path.exists(os.path.join(d0, "C_ref5700.bin")), flush=True)

dirs = sorted(glob.glob(os.path.join(VDIR, "M*_N*")))
if os.path.exists(os.path.join(d0, "C_ref5700.bin")):
    for d in dirs:
        if os.path.exists(os.path.join(d, "C_ref5700.bin")):
            continue
        m = re.search(r"M(\d+)_N(\d+)$", d)
        M, N = int(m.group(1)), int(m.group(2))
        rc, out = run(f"./ref5700 {M} {N} {N} gfx1010 {d} 2>&1 | tail -1", 300)
        print(out, flush=True)

for d in dirs:
    m = re.search(r"M(\d+)_N(\d+)$", d)
    M, N = int(m.group(1)), int(m.group(2))
    rc, out = run(f"python3 compare.py {d} {M} {N} {N}", 900, extra_env={"PYTHONPATH": PYLIBS})
    print(out.strip().splitlines()[-1] if out.strip() else "NO_OUTPUT", flush=True)
print("DONE_VERIFY_REPAIR", flush=True)
