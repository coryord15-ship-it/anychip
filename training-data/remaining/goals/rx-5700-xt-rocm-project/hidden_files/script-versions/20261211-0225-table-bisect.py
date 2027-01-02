#!/usr/bin/env python3
"""Bisect the segfault: rebuild the side table WITHOUT the one
cross-file entry (M=128@2048 -> 87132, whose solution lives in a
different .dat). If the library loads and picks move, cross-file
references are the poison; then locate 87132's home file and put
that entry in its own file's table instead.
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
        return r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return f"HANG after {timeout}s"

edit = r'''
import msgpack, sys
side, fname = sys.argv[1], sys.argv[2]
path = f"{side}/{fname}"
with open(path, "rb") as fh:
    data = msgpack.unpack(fh, raw=False, strict_map_key=False)
table = data["library"]["rows"][0]["library"]["table"]
shapes = []
with open("~/joe-link/gap-probe/screen-full-results.txt") as fh:
    for line in fh:
        if "defaultTF" not in line:
            continue
        p = dict(x.split("=", 1) for x in line.split() if "=" in x)
        d, b = float(p["defaultTF"]), float(p["bestTF"])
        if b / d >= 1.2:
            idx = int.from_bytes(bytes.fromhex(p["bestId"])[:4], "little")
            if (int(p["M"]), int(p["N"])) == (128, 2048):
                print("SKIPPING cross-file entry 128@2048 ->", idx)
                continue
            shapes.append((int(p["M"]), int(p["N"]), idx))
for M, N, idx in shapes:
    key = [M, N, 1, N]
    ex = [e for e in table if e["key"] == key]
    if ex:
        for e in ex:
            e["index"] = idx
    else:
        table.append({"key": key, "index": idx})
print("entries after:", len(table), "shapes written:", len(shapes))
with open(path, "wb") as fh:
    fh.write(msgpack.packb(data, use_bin_type=True))
print("REPACKED_V1_NO_CROSSFILE")
'''
with open(os.path.join(WORK, "edit_v1.py"), "w") as f:
    f.write(edit)
print(run(f"cp {SIDE}/{FNAME}.stock-backup {SIDE}/{FNAME} && python3 edit_v1.py {SIDE} {FNAME}", 900,
          extra_env={"PYTHONPATH": PYLIBS}), flush=True)
for tag, args in (("V1_1024_2048", "1024 2048 2048"), ("V1_256_2048", "256 2048 2048"), ("V1_128_4096", "128 4096 4096")):
    print(tag, run(f"timeout 300 ./proof1201b {args} 2>&1 | grep -E 'PROOF|ERR|Segmentation'", 400,
                   extra_env={"HIPBLASLT_TENSILE_LIBPATH": SIDE}), flush=True)

find = r'''
import msgpack, glob, os
for path in sorted(glob.glob("~/hipblaslt-override/library/*gfx1201*.dat")):
    try:
        with open(path, "rb") as fh:
            d = msgpack.unpack(fh, raw=False, strict_map_key=False)
    except Exception:
        continue
    sols = d.get("solutions") or []
    ids = {s.get("index") for s in sols if isinstance(s, dict)}
    if 87132 in ids:
        rows = (d.get("library") or {}).get("rows") or []
        tbl = 0
        props = None
        if rows:
            lib0 = rows[0].get("library") or {}
            tbl = len(lib0.get("table") or [])
            props = lib0.get("properties")
        print("HOME", os.path.basename(path), "solutions:", len(sols), "table entries:", tbl, "props:", props)
'''
with open(os.path.join(WORK, "find_home.py"), "w") as f:
    f.write(find)
print(run("python3 find_home.py", 600, extra_env={"PYTHONPATH": PYLIBS}), flush=True)
print("DONE_TABLE_BISECT", flush=True)
