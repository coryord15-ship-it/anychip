#!/usr/bin/env python3
"""Dat recon 4 (read-only): in every gfx1201 HH .dat, find the table
entries for our exact keys and report the solution index they point
at today. Confirmation target: [1024,2048,1,2048] -> 86120 (the
default algo's index from the screen runs).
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

probe = r'''
import msgpack, glob
KEYS = [[1024, 2048, 1, 2048], [128, 2048, 1, 2048], [2048, 4096, 1, 4096],
        [512, 2048, 1, 2048], [3712, 2048, 1, 2048], [1024, 4096, 1, 4096]]
def walk(node, path, fname, depth=0):
    if depth > 6:
        return
    if isinstance(node, dict):
        if "key" in node and "index" in node and isinstance(node.get("key"), list):
            if node["key"] in KEYS:
                print(f"{fname} key={node['key']} -> index={node['index']} speed={node.get('speed')}")
        for v in node.values():
            walk(v, path, fname, depth + 1)
    elif isinstance(node, list):
        for v in node:
            walk(v, path, fname, depth + 1)
for path in sorted(glob.glob("/opt/rocm/lib/hipblaslt/library/*gfx1201*.dat")):
    fname = path.split("/")[-1]
    if "HH" not in fname:
        continue
    with open(path, "rb") as fh:
        data = msgpack.unpack(fh, raw=False, strict_map_key=False)
    sols = data.get("solutions") or []
    if sols:
        idxs = [s.get("index") for s in sols if isinstance(s, dict)]
        print(f"{fname}: sols={len(sols)} idx range {min(idxs)}..{max(idxs)}")
    walk(data.get("library"), "", fname)
'''
with open(os.path.join(WORK, "dat_probe4.py"), "w") as f:
    f.write(probe)
print(run("python3 dat_probe4.py", 900, extra_env={"PYTHONPATH": PYLIBS}), flush=True)
print("DONE_DAT_RECON4", flush=True)
