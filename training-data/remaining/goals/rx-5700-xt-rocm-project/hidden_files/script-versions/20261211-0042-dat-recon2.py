#!/usr/bin/env python3
"""Dat recon 2 (read-only): list every gfx1201 .dat, unpack each, and
report which ones carry solution ids in our winner/default range
(85900-86200) plus the top-level structure of the best candidate.
"""
import subprocess, os

WORK = "~/joe-link/gap-probe"
PYLIBS = os.path.join(WORK, "pylibs")

def run(cmd, timeout=900, cwd=WORK, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
        return r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return f"HANG after {timeout}s"

print(run("ls -la /opt/rocm/lib/hipblaslt/library/*gfx1201*.dat"), flush=True)

probe = r'''
import msgpack, glob, sys
targets = {85943, 85920, 86120}
for path in sorted(glob.glob("/opt/rocm/lib/hipblaslt/library/*gfx1201*.dat")):
    try:
        with open(path, "rb") as f:
            data = msgpack.unpack(f, raw=False, strict_map_key=False)
    except Exception as e:
        print(path.split("/")[-1], "UNPACK_ERR", e)
        continue
    info = []
    if isinstance(data, dict):
        info.append("keys=" + ",".join(str(k)[:30] for k in list(data.keys())[:10]))
        sols = data.get("solutions")
        if isinstance(sols, dict):
            ids = list(sols.keys())
            info.append(f"solutions dict n={len(ids)} sample={ids[:5]}")
            hit = [t for t in targets if t in sols or str(t) in sols]
            if hit:
                info.append(f"TARGET_HITS={hit}")
        elif isinstance(sols, list):
            info.append(f"solutions list n={len(sols)} first={str(sols[0])[:120] if sols else None}")
        lib = data.get("library")
        info.append(f"library type={type(lib).__name__}" + (f" keys={list(lib.keys())[:10]}" if isinstance(lib, dict) else ""))
    print(path.split("/")[-1], "|", " | ".join(info))
'''
with open(os.path.join(WORK, "dat_probe2.py"), "w") as f:
    f.write(probe)
print(run("python3 dat_probe2.py", 900, extra_env={"PYTHONPATH": PYLIBS}), flush=True)
print("DONE_DAT_RECON2", flush=True)
