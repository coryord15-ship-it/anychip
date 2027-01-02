#!/usr/bin/env python3
"""Second witness, second attempt: the stock /opt/rocm rocBLAS aborts
on gfx1010 (rc=134). Relink ref5700 against the R1 from-source rocBLAS
side prefix (~/rocblas-gfx1010-install) and rerun the 5700 reference
for all shapes, then re-run the compares.
"""
import subprocess, os, glob, re

WORK = "~/joe-link/gap-probe"
PYLIBS = os.path.join(WORK, "pylibs")
PREFIX = "~/rocblas-gfx1010-install"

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

rc, out = run(f"ls {PREFIX}/lib/ 2>&1 | head -5; ls {PREFIX}/lib/cmake 2>/dev/null | head -3", 60)
print(out, flush=True)
rc, out = run("hipcc -O2 -o ref5700r1 ref5700.cpp -I/opt/rocm/include "
              f"-L{PREFIX}/lib -L/opt/rocm/lib -lrocblas -lamdhip64 "
              f"-Wl,-rpath,{PREFIX}/lib -Wl,-rpath,/opt/rocm/lib 2>&1 | tail -3; ls -la ref5700r1 2>&1", 600)
print(out, flush=True)
if not os.path.exists(os.path.join(WORK, "ref5700r1")):
    print("REF_R1_LINK_FAILED", flush=True)
    raise SystemExit(10)

VDIR = os.path.join(WORK, "verify")
d0 = os.path.join(VDIR, "M128_N2048")
rc, out = run(f"./ref5700r1 128 2048 2048 gfx1010 {d0}", 300)
print("single rc=", rc, out, flush=True)
print("ref bin exists:", os.path.exists(os.path.join(d0, "C_ref5700.bin")), flush=True)
if not os.path.exists(os.path.join(d0, "C_ref5700.bin")):
    print("REF_R1_STILL_BROKEN", flush=True)
    raise SystemExit(11)

dirs = sorted(glob.glob(os.path.join(VDIR, "M*_N*")))
for d in dirs:
    if os.path.exists(os.path.join(d, "C_ref5700.bin")):
        continue
    m = re.search(r"M(\d+)_N(\d+)$", d)
    M, N = int(m.group(1)), int(m.group(2))
    rc, out = run(f"./ref5700r1 {M} {N} {N} gfx1010 {d} 2>&1 | tail -1", 300)
    print(out, flush=True)

for d in dirs:
    m = re.search(r"M(\d+)_N(\d+)$", d)
    M, N = int(m.group(1)), int(m.group(2))
    rc, out = run(f"python3 compare.py {d} {M} {N} {N}", 900, extra_env={"PYTHONPATH": PYLIBS})
    print(out.strip().splitlines()[-1] if out.strip() else "NO_OUTPUT", flush=True)
print("DONE_REF5700_R1", flush=True)
