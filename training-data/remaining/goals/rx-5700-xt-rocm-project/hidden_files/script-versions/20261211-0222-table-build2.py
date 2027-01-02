#!/usr/bin/env python3
"""Table build, fixed: the sweep results lines carry no K field
(both families are N=K, so K=N). Restore side .dat from the stock
backup, add/replace all ratio>=1.2 entries, repack, then proof all
14 shapes under the override with the expected winner id printed
next to the actual default pick.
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
solids = {s["index"] for s in data["solutions"]}
print("entries before:", len(table), "solutions in file:", len(solids))
shapes = []
with open("~/joe-link/gap-probe/screen-full-results.txt") as fh:
    for line in fh:
        if "defaultTF" not in line:
            continue
        p = dict(x.split("=", 1) for x in line.split() if "=" in x)
        d, b = float(p["defaultTF"]), float(p["bestTF"])
        if b / d >= 1.2:
            idx = int.from_bytes(bytes.fromhex(p["bestId"])[:4], "little")
            shapes.append((int(p["M"]), int(p["N"]), int(p["N"]), idx, p["bestId"], d, b))
print("verified shapes (ratio>=1.2):", len(shapes))
for M, N, K, idx, bid, d, b in shapes:
    key = [M, N, 1, K]
    ex = [e for e in table if e["key"] == key]
    if ex:
        for e in ex:
            e["index"] = idx
        act = "REPLACED"
    else:
        table.append({"key": key, "index": idx})
        act = "ADDED"
    print(f"{act} key={key} -> {idx} ({bid}) in_file={idx in solids} stock {d:.1f} -> best {b:.1f}")
print("entries after:", len(table))
with open(path, "wb") as fh:
    fh.write(msgpack.packb(data, use_bin_type=True))
print("REPACKED", path)
'''
with open(os.path.join(WORK, "edit_all.py"), "w") as f:
    f.write(edit)
print(run(f"cp {SIDE}/{FNAME}.stock-backup {SIDE}/{FNAME} && python3 edit_all.py {SIDE} {FNAME}", 900,
          extra_env={"PYTHONPATH": PYLIBS}), flush=True)

expect = r'''
import sys
want = {}
with open("~/joe-link/gap-probe/screen-full-results.txt") as fh:
    for line in fh:
        if "defaultTF" not in line:
            continue
        p = dict(x.split("=", 1) for x in line.split() if "=" in x)
        if float(p["bestTF"]) / float(p["defaultTF"]) >= 1.2:
            want[(int(p["M"]), int(p["N"]))] = p["bestId"]
for (M, N), bid in sorted(want.items()):
    print(f"EXPECT M={M} N={N} winnerId={bid}")
'''
with open(os.path.join(WORK, "expect.py"), "w") as f:
    f.write(expect)
print(run("python3 expect.py"), flush=True)

shapes = [(128,2048),(256,2048),(512,2048),(640,2048),(768,2048),(896,2048),(1024,2048),(3712,2048),
          (128,4096),(256,4096),(640,4096),(768,4096),(896,4096),(1024,4096)]
for M, NK in shapes:
    out = run(f"timeout 300 ./proof1201b {M} {NK} {NK} 2>&1 | grep -E 'PROOF|ERR'", 400,
              extra_env={"HIPBLASLT_TENSILE_LIBPATH": SIDE})
    print(f"OVERRIDE_{M}_{NK}", out, flush=True)
print("DONE_TABLE_BUILD2", flush=True)
