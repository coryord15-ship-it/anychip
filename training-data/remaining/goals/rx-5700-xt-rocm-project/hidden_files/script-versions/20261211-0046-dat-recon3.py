#!/usr/bin/env python3
"""Dat recon 3 (read-only): zoom into the gfx1201 FP16 (HH) .dat files —
solution dict keys, library row structure, and any rows that mention
our problem sizes (1024 / 2048).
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
import msgpack, glob, json
files = sorted(glob.glob("/opt/rocm/lib/hipblaslt/library/*HH* gfx1201*.dat".replace(" ", "")))
files = [f for f in glob.glob("/opt/rocm/lib/hipblaslt/library/*gfx1201*.dat") if "HH" in f]
for path in files:
    name = path.split("/")[-1]
    with open(path, "rb") as fh:
        data = msgpack.unpack(fh, raw=False, strict_map_key=False)
    sols = data["solutions"]
    lib = data["library"]
    print("=" * 20, name)
    print("solutions:", len(sols), "sol0 keys:", list(sols[0].keys())[:15] if sols else None)
    if sols:
        s0 = sols[0]
        for k in ("index", "name"):
            if k in s0:
                print(" sol0", k, "=", str(s0[k])[:100])
    print("library type:", lib.get("type"), "rows:", len(lib.get("rows", [])))
    rows = lib.get("rows", [])
    for r in rows[:2]:
        print(" row sample:", json.dumps(r, default=str)[:400])
    hits = [r for r in rows if "1024" in json.dumps(r, default=str)]
    print("rows mentioning 1024:", len(hits))
    for r in hits[:3]:
        print("  hit:", json.dumps(r, default=str)[:400])
'''
with open(os.path.join(WORK, "dat_probe3.py"), "w") as f:
    f.write(probe)
print(run("python3 dat_probe3.py", 900, extra_env={"PYTHONPATH": PYLIBS}), flush=True)
print("DONE_DAT_RECON3", flush=True)
