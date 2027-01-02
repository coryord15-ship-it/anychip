#!/usr/bin/env python3
"""Fix the last shape: add [128, 2048, 1, 2048] -> 87132 to the
table of the file that actually owns solution 87132 (the no-bias
HH file), in the side copy. Then proof 128@2048, re-proof
1024@2048, and a healthy control. If 128 moves, run the full
14-shape override proof as the final gate.
"""
import subprocess, os

WORK = "~/joe-link/gap-probe"
PYLIBS = os.path.join(WORK, "pylibs")
SIDE = "~/hipblaslt-override/library"
HOME = "TensileLibrary_HH_HH_HA_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.dat"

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
print("home-file entries before:", len(table))
key = [128, 2048, 1, 2048]
ex = [e for e in table if e["key"] == key]
if ex:
    for e in ex:
        e["index"] = 87132
    print("REPLACED existing entry")
else:
    table.append({"key": key, "index": 87132})
    print("ADDED entry")
print("home-file entries after:", len(table))
with open(path, "wb") as fh:
    fh.write(msgpack.packb(data, use_bin_type=True))
print("REPACKED_HOME")
'''
with open(os.path.join(WORK, "edit_home.py"), "w") as f:
    f.write(edit)
print(run(f"cp {SIDE}/{HOME} {SIDE}/{HOME}.stock-backup && python3 edit_home.py {SIDE} {HOME}", 900,
          extra_env={"PYTHONPATH": PYLIBS}), flush=True)

env = {"HIPBLASLT_TENSILE_LIBPATH": SIDE}
moved = False
out = run("timeout 300 ./proof1201b 128 2048 2048 2>&1 | grep -E 'PROOF|ERR|Segmentation'", 400, extra_env=env)
print("FIX_128_2048", out, flush=True)
moved = "5c540100" in out
print("MOVED" if moved else "NOT_MOVED", flush=True)
print("RE_1024_2048", run("timeout 300 ./proof1201b 1024 2048 2048 2>&1 | grep -E 'PROOF|ERR'", 400, extra_env=env), flush=True)
print("CTRL_2048_4096", run("timeout 300 ./proof1201b 2048 4096 4096 2>&1 | grep -E 'PROOF|ERR'", 400, extra_env=env), flush=True)
if moved:
    shapes = [(128,2048),(256,2048),(512,2048),(640,2048),(768,2048),(896,2048),(1024,2048),(3712,2048),
              (128,4096),(256,4096),(640,4096),(768,4096),(896,4096),(1024,4096)]
    for M, NK in shapes:
        o = run(f"timeout 300 ./proof1201b {M} {NK} {NK} 2>&1 | grep -E 'PROOF|ERR'", 400, extra_env=env)
        print(f"FINAL_{M}_{NK}", o, flush=True)
print("DONE_TABLE_FIX128", flush=True)
