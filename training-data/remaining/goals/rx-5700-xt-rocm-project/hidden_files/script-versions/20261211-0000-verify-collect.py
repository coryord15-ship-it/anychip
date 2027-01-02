#!/usr/bin/env python3
"""Re-run the numpy compares for every verified shape (the C_*.bin
outputs persist on disk) and print just the VERIFY verdict lines.
"""
import subprocess, os, glob, re

WORK = "~/joe-link/gap-probe"

def run(cmd, timeout=600, cwd=WORK):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -99, f"HANG after {timeout}s"

dirs = sorted(glob.glob(os.path.join(WORK, "verify", "M*_N*")))
print(f"SHAPE_DIRS {len(dirs)}", flush=True)
for d in dirs:
    m = re.search(r"M(\d+)_N(\d+)$", d)
    M, N = int(m.group(1)), int(m.group(2))
    have = [os.path.basename(p) for p in glob.glob(os.path.join(d, "*.bin"))]
    rc, out = run(f"python3 compare.py {d} {M} {N} {N}", 900)
    line = out.strip().splitlines()[-1] if out.strip() else "NO_OUTPUT"
    print(f"{line} | files={','.join(sorted(have))}", flush=True)
print("DONE_VERIFY_COLLECT", flush=True)
