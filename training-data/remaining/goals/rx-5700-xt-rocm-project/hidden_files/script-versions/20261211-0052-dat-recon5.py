#!/usr/bin/env python3
"""Dat recon 5 (read-only): hunt the integers 86120 (default pick at
1024@2048) and 85943 (winner) as VALUES anywhere in every gfx1201 HH
.dat, printing the containing structure. Also dump row/library types
for the two prime-suspect files.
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
TARGETS = {86120, 85943}
def hunt(node, fname, trail, depth=0):
    if depth > 8:
        return
    if isinstance(node, dict):
        for k, v in node.items():
            if isinstance(v, int) and v in TARGETS:
                print(f"{fname} HIT value={v} at {trail} key={k} ctx={json.dumps(node, default=str)[:300]}")
            else:
                hunt(v, fname, trail + "/" + str(k)[:20], depth + 1)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            hunt(v, fname, trail + f"[{i}]", depth + 1)
for path in sorted(glob.glob("/opt/rocm/lib/hipblaslt/library/*gfx1201*.dat")):
    fname = path.split("/")[-1]
    if "HH" not in fname:
        continue
    with open(path, "rb") as fh:
        data = msgpack.unpack(fh, raw=False, strict_map_key=False)
    hunt(data.get("library"), fname, "library")
print("---- row types in prime files ----")
for path in sorted(glob.glob("/opt/rocm/lib/hipblaslt/library/*gfx1201*.dat")):
    fname = path.split("/")[-1]
    if "Bias_SAV_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk" not in fname and "HH_SH_HA_UA_Type_HS_HPA_Contraction_l_Ailk_Bljk" not in fname:
        continue
    with open(path, "rb") as fh:
        data = msgpack.unpack(fh, raw=False, strict_map_key=False)
    lib = data["library"]
    print(fname, "lib keys:", list(lib.keys()))
    rows = lib.get("rows", [])
    print(" rows:", len(rows))
    for r in rows[:6]:
        if isinstance(r, dict):
            inner = r.get("library", {})
            print("  row pred:", json.dumps(r.get("predicate"), default=str)[:120],
                  "| lib type:", inner.get("type") if isinstance(inner, dict) else type(inner).__name__)
'''
with open(os.path.join(WORK, "dat_probe5.py"), "w") as f:
    f.write(probe)
print(run("python3 dat_probe5.py", 900, extra_env={"PYTHONPATH": PYLIBS}), flush=True)
print("DONE_DAT_RECON5", flush=True)
