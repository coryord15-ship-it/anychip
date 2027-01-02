#!/usr/bin/env python3
"""Survey B8: scan ALL rows of the Alik_Bljk Bias_SAV file for the shape key,
then prove the table-edit mechanism steers the TN caller's pick: point the key
at a known-slow solution (86244, the NN stock bad pick) in a side dir and
confirm proof_tn's default follows."""
import os, subprocess
os.nice(10)
HOME = "~"
D = f"{HOME}/survey/b"
FNAME = "TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1201.dat"
STOCK = "/opt/rocm/lib/hipblaslt/library"
def out(s=""): print(s, flush=True)
def run(cmd, timeout=900, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
DRIVER = r'''
import msgpack, os, subprocess, sys
FNAME = "TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1201.dat"
STOCK = "/opt/rocm/lib/hipblaslt/library"
KEY = [1024, 2048, 1, 2048]
with open(f"{STOCK}/{FNAME}", "rb") as f:
    data = msgpack.unpack(f, raw=False, strict_map_key=False)
rows = (data.get("library") or {}).get("rows") or []
print(f"rows: {len(rows)}")
target_row = None
for i, row in enumerate(rows):
    lib = row.get("library") or {}
    tbl = lib.get("table") or []
    hit = [e for e in tbl if e.get("key") == KEY]
    print(f"row {i}: table={len(tbl)} key_hit={hit} props={str(row.get('library',{}).get('properties'))[:100]}")
    if len(tbl) > 100: target_row = i
sols = data.get("solutions") or []
ids = [s.get("index") for s in sols if isinstance(s, dict)]
print("solutions:", len(ids), "| 86244 present:", 86244 in ids, "| 86617 present:", 86617 in ids)
assert target_row is not None
tbl = rows[target_row]["library"]["table"]
hit = [e for e in tbl if e.get("key") == KEY]
print("target row", target_row, "existing entry:", hit)
# mechanism check: point the key at 86244 in a side dir
if hit:
    for e in hit: e["index"] = 86244
else:
    tbl.append({"key": KEY, "index": 86244})
side = "~/survey/b/side-mech"
os.makedirs(side, exist_ok=True)
for f in os.listdir(STOCK):
    dst = os.path.join(side, f)
    if f == FNAME: continue
    if not os.path.exists(dst): os.symlink(os.path.join(STOCK, f), dst)
with open(os.path.join(side, FNAME), "wb") as f:
    f.write(msgpack.packb(data, use_bin_type=True))
print("side dir ready:", side)
'''
open("/tmp/b8_driver.py", "w").write(DRIVER)
rc, o = run("python3 /tmp/b8_driver.py", timeout=600)
out(o[-1800:])
env = {"TENSILE_AUTO_GSU_ALGO": "1", "HIP_VISIBLE_DEVICES": "0", "PT_SKIP_GRADE": "1"}
rc, o = run(f"{D}/proof_tn 1024 2048 2048", timeout=600, env=env)
out(f"== STOCK rc={rc}"); out(o[-400:])
env2 = dict(env); env2["HIPBLASLT_TENSILE_LIBPATH"] = f"{D}/side-mech"
rc, o = run(f"{D}/proof_tn 1024 2048 2048", timeout=600, env=env2)
out(f"== SIDE(->86244) rc={rc}"); out(o[-400:])
out("B8 DONE")
