#!/usr/bin/env python3
"""Bypass step 3 recon (read-only): understand the gfx1201 HH/HS .dat
structure — how problems map to solution indices — and find the
matching source YAML logic files if they exist.
"""
import subprocess, os

WORK = "~/joe-link/gap-probe"
PYLIBS = os.path.join(WORK, "pylibs")

def run(cmd, timeout=600, cwd=WORK, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
        return r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return f"HANG after {timeout}s"

DAT = "/opt/rocm/lib/hipblaslt/library/TensileLibrary_HH_HH_HA_UA_Type_HS_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.dat"
print(run(f"ls -la /opt/rocm/lib/hipblaslt/library/ | grep -iE 'HH_HH|HH_SH' ; ls -la {DAT}"), flush=True)
print(run("find ~/src/rocm-libraries/projects/hipblaslt -iname '*gfx1201*' -name '*.yaml' 2>/dev/null | head -10; "
          "find ~/src/rocm-libraries/projects/hipblaslt -type d -iname 'Logic' 2>/dev/null | head -5"), flush=True)

probe = r'''
import msgpack, sys
path = sys.argv[1]
with open(path, "rb") as f:
    data = msgpack.unpack(f, raw=False, strict_map_key=False)
def describe(x, depth=0, name="root"):
    pad = "  " * depth
    if isinstance(x, dict):
        print(f"{pad}{name}: dict keys={list(x.keys())[:20]}")
        if depth < 2:
            for k in list(x.keys())[:12]:
                describe(x[k], depth + 1, str(k)[:40])
    elif isinstance(x, list):
        print(f"{pad}{name}: list len={len(x)}")
        if x and depth < 2:
            describe(x[0], depth + 1, "[0]")
    else:
        print(f"{pad}{name}: {type(x).__name__} = {str(x)[:80]}")
describe(data)
'''
with open(os.path.join(WORK, "dat_probe.py"), "w") as f:
    f.write(probe)
print(run(f"python3 dat_probe.py {DAT}", 600, extra_env={"PYTHONPATH": PYLIBS}), flush=True)
print("DONE_DAT_RECON", flush=True)
