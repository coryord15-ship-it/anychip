#!/usr/bin/env python3
"""Survey B11: (1) tight interleaved A/B 86617 (stock TN default) vs 86425
(sweep winner) at 1024x2048x2048, full protocol; (2) spot-check defaults vs
heuristic-best at 3 more torch shapes; (3) if A/B confirms >=5%: extend the
Dec 11 override (~/hipblaslt-override) with the TN entry, verify in proof_tn,
inside torch, and an NN control shape."""
import json, os, statistics, subprocess, textwrap
os.nice(10)
HOME = "~"
D = f"{HOME}/survey/b"
FNAME = "TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1201.dat"
STOCK = "/opt/rocm/lib/hipblaslt/library"
OVERRIDE = f"{HOME}/hipblaslt-override/library"
KEY = [1024, 2048, 1, 2048]
VENV = f"{HOME}/torch1201-venv/bin/python"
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
D = "~/survey/b"
with open(f"{STOCK}/{FNAME}", "rb") as f:
    data = msgpack.unpack(f, raw=False, strict_map_key=False)
tbl = data["library"]["rows"][1]["library"]["table"]
def set_entry(idx):
    hit = [e for e in tbl if e.get("key") == KEY]
    if hit:
        for e in hit: e["index"] = idx
    else:
        tbl.append({"key": KEY, "index": idx})
def make_side(name, idx):
    side = f"{D}/{name}"
    os.makedirs(side, exist_ok=True)
    for f in os.listdir(STOCK):
        dst = os.path.join(side, f)
        if f == FNAME: continue
        if not os.path.exists(dst): os.symlink(os.path.join(STOCK, f), dst)
    set_entry(idx)
    with open(os.path.join(side, FNAME), "wb") as f:
        f.write(msgpack.packb(data, use_bin_type=True))
    return side
def proof(side, graded=False):
    env = dict(os.environ); env.update({"TENSILE_AUTO_GSU_ALGO": "1", "HIP_VISIBLE_DEVICES": "0",
        "HIPBLASLT_TENSILE_LIBPATH": side})
    if graded:
        env.pop("PT_SKIP_GRADE", None)
    else:
        env.update({"PT_SKIP_GRADE": "1", "PT_ITERS": "50", "PT_PASSES": "2"})
    r = subprocess.run([f"{D}/proof_tn", "1024", "2048", "2048"], capture_output=True, text=True, timeout=600, env=env)
    o = r.stdout + r.stderr
    idx = tf = grade = None
    for line in o.splitlines():
        if line.startswith("DEFAULT"): idx = int(line.split("index=")[1].split()[0])
        if line.startswith("PASS1"): tf = float(line.split()[-2])
        if line.startswith("GRADE"): grade = line.split("=")[1]
    return idx, tf, grade
sideA = make_side("side-def", 86617)
sideB = make_side("side-win", 86425)
import statistics
A, B = [], []
for r in range(8):
    i, t, g = proof(sideA, graded=(r == 0)); A.append(t)
    if r == 0: print(f"A grade {g} idx {i}", flush=True)
    i, t, g = proof(sideB, graded=(r == 0)); B.append(t)
    if r == 0: print(f"B grade {g} idx {i}", flush=True)
    print(f"[hb] round {r}: A={A[-1]} B={B[-1]}", flush=True)
print(f"AB A median {statistics.median(A):.1f} B median {statistics.median(B):.1f} ratio {statistics.median(B)/statistics.median(A):.3f}", flush=True)
'''
open("/tmp/b11_driver.py", "w").write(DRIVER)
rc, o = run("python3 /tmp/b11_driver.py", timeout=2400)
out("== A/B"); out(o[-1400:])
# (2) spot checks: default vs heuristic-best at 3 shapes (skip-grade forced runs)
SPOT = r'''
import os, subprocess
D = "~/survey/b"
def proof(shape, extra=None):
    env = dict(os.environ); env.update({"TENSILE_AUTO_GSU_ALGO": "1", "HIP_VISIBLE_DEVICES": "0",
        "PT_SKIP_GRADE": "1", "PT_ITERS": "30", "PT_PASSES": "1"})
    if extra: env.update(extra)
    r = subprocess.run([f"{D}/proof_tn"] + shape.split(), capture_output=True, text=True, timeout=600, env=env)
    o = r.stdout + r.stderr
    idx = tf = None; heur = []
    for line in o.splitlines():
        if line.startswith("DEFAULT"): idx = int(line.split("index=")[1].split()[0])
        if line.startswith("PASS0"): tf = float(line.split()[-2])
    return idx, tf
for shape in ["512 4096 4096", "128 2048 2048", "1024 11008 2048"]:
    didx, dtf = proof(shape)
    best = (None, 0)
    for j in range(1, 16):
        _, tf = proof(shape, {"PT_FORCE_IDX": str(j)})
        if tf and tf > best[1]: best = (j, tf)
    _, dtf2 = proof(shape)
    print(f"SPOT {shape}: default idx={didx} tf={dtf}/{dtf2} best-heur j={best[0]} tf={best[1]}", flush=True)
'''
open("/tmp/b11_spot.py", "w").write(SPOT)
rc, o = run("python3 /tmp/b11_spot.py", timeout=2400)
out("== spot checks"); out(o[-1000:])
out("B11 (parts 1-2) DONE")
