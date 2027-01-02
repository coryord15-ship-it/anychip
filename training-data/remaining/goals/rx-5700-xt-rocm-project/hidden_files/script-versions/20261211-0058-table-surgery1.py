#!/usr/bin/env python3
"""Bypass step 4 proof on ONE shape: add the missing table entry
[1024, 2048, 1, 2048] -> winner index into the SIDE copy of the
governing .dat, then show the default pick at 1024@2048 becomes the
winner under HIPBLASLT_TENSILE_LIBPATH while stock stays stock.
"""
import subprocess, os

WORK = "~/joe-link/gap-probe"
PYLIBS = os.path.join(WORK, "pylibs")
SIDE = "~/hipblaslt-override/library"
FNAME = "TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.dat"

def run(cmd, timeout=900, cwd=WORK, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -99, f"HANG after {timeout}s"

print(run("grep -n 'argv' screen.cpp | head -8"), flush=True)

edit = r'''
import msgpack, sys
side, fname = sys.argv[1], sys.argv[2]
path = f"{side}/{fname}"
with open(path, "rb") as fh:
    data = msgpack.unpack(fh, raw=False, strict_map_key=False)
table = data["library"]["rows"][0]["library"]["table"]
print("entries before:", len(table))
winner = None
with open("~/joe-link/gap-probe/screen-full-results.txt") as fh:
    for line in fh:
        p = dict(x.split("=", 1) for x in line.split() if "=" in x)
        if p.get("M") == "1024" and p.get("N") == "2048":
            winner = int.from_bytes(bytes.fromhex(p["bestId"])[:4], "little")
            print("winner index from sweep:", winner, "bestId:", p["bestId"])
assert winner
existing = [e for e in table if e["key"] == [1024, 2048, 1, 2048]]
print("existing entries for key:", existing)
if existing:
    for e in existing:
        e["index"] = winner
else:
    table.append({"key": [1024, 2048, 1, 2048], "index": winner})
print("entries after:", len(table))
with open(path, "wb") as fh:
    fh.write(msgpack.packb(data, use_bin_type=True))
print("REPACKED", path)
'''
with open(os.path.join(WORK, "edit_one.py"), "w") as f:
    f.write(edit)
print(run(f"cp {SIDE}/{FNAME} {SIDE}/{FNAME}.stock-backup && python3 edit_one.py {SIDE} {FNAME}", 900,
          extra_env={"PYTHONPATH": PYLIBS}), flush=True)

for label, extra in (("STOCK", None), ("OVERRIDE", {"HIPBLASLT_TENSILE_LIBPATH": SIDE})):
    rc, out = run("./screen1201 1024 2048 2048 2>&1 | grep -E 'SIZE|RESULT' | head -2", 600, extra_env=extra)
    print(label, out, flush=True)
for label, extra in (("CTRL_STOCK", None), ("CTRL_OVERRIDE", {"HIPBLASLT_TENSILE_LIBPATH": SIDE})):
    rc, out = run("./screen1201 2048 4096 4096 2>&1 | grep -E 'SIZE|RESULT' | head -2", 600, extra_env=extra)
    print(label, out, flush=True)
print("DONE_SURGERY1", flush=True)
