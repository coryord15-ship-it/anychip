#!/usr/bin/env python3
"""Survey B16b: locate solution 87169 (the (4096,512,4096) stock default) —
B16's find_home missed it (solutions may be a dict, or the home is outside the
HH_HH_HA glob). Robust search over ALL gfx1201 .dat files, then sweep the
home file at key [4096,512,1,4096] with the same A/B + install protocol."""
import os, subprocess
os.nice(10)
HOME = "~"
def out(s=""): print(s, flush=True)
def run(cmd, timeout=6900, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
DRIVER = r'''
import msgpack, os, subprocess, json, time, glob, statistics
D = "~/survey/b"
STOCK = "/opt/rocm/lib/hipblaslt/library"
OVERRIDE = "~/hipblaslt-override/library"
TARGET = 87169
def load(path):
    with open(path, "rb") as f: return msgpack.unpack(f, raw=False, strict_map_key=False)
def sol_ids(data):
    sols = data.get("solutions")
    if isinstance(sols, dict):
        out = set()
        for k, v in sols.items():
            out.add(k)
            if isinstance(v, dict) and "index" in v: out.add(v["index"])
        return out
    if isinstance(sols, list):
        return {s.get("index") for s in sols if isinstance(s, dict)}
    return set()
home = None
for path in sorted(glob.glob(f"{STOCK}/*gfx1201.dat")):
    try: data = load(path)
    except Exception: continue
    if TARGET in sol_ids(data):
        rows = (data.get("library") or {}).get("rows") or []
        sizes = [len((r.get("library") or {}).get("table") or []) for r in rows]
        print(f"FOUND 87169 in {os.path.basename(path)}: rows={len(rows)} table sizes={sizes} nsols={len(sol_ids(data))}", flush=True)
        if home is None and rows: home = (os.path.basename(path), data)
if home is None:
    print("87169 NOT FOUND in any .dat solutions - sweep impossible", flush=True)
    raise SystemExit
fname, data = home
rows = data["library"]["rows"]
br = max(range(len(rows)), key=lambda i: len((rows[i].get("library") or {}).get("table") or []))
ids = sorted(x for x in sol_ids(data) if isinstance(x, int))
print(f"home={fname} big row={br} candidates={len(ids)}", flush=True)
KEY = [4096, 512, 1, 4096]
SHAPE = "4096 512 4096"
side = f"{D}/side-sweep-4096"
os.makedirs(side, exist_ok=True)
for f in os.listdir(STOCK):
    dst = os.path.join(side, f)
    if f == fname: continue
    if not os.path.exists(dst): os.symlink(os.path.join(STOCK, f), dst)
spath = os.path.join(side, fname)
tbl = rows[br]["library"]["table"]
def set_entry(idx):
    hit = [e for e in tbl if e.get("key") == KEY]
    if hit:
        for e in hit: e["index"] = idx
    else:
        tbl.append({"key": KEY, "index": idx})
    with open(spath, "wb") as f: f.write(msgpack.packb(data, use_bin_type=True))
def proof(env_extra=None, graded=False, iters="25", passes="1"):
    env = dict(os.environ); env.update({"TENSILE_AUTO_GSU_ALGO": "1", "HIP_VISIBLE_DEVICES": "0"})
    if not graded: env.update({"PT_SKIP_GRADE": "1", "PT_ITERS": iters, "PT_PASSES": passes})
    if env_extra: env.update(env_extra)
    r = subprocess.run([f"{D}/proof_tn"] + SHAPE.split(), capture_output=True, text=True, timeout=600, env=env)
    o = r.stdout + r.stderr
    idx = tf = None
    for line in o.splitlines():
        if line.startswith("DEFAULT"): idx = int(line.split("index=")[1].split()[0])
        if line.startswith("PASS0"): tf = float(line.split()[-2])
        if line.startswith("PASS1"): tf = float(line.split()[-2])
    return idx, tf
env_side = {"HIPBLASLT_TENSILE_LIBPATH": side}
# steering sanity with the default itself
set_entry(TARGET)
got, tf = proof(env_side)
print(f"steer sanity: set {TARGET} -> got {got} tf={tf}", flush=True)
results = {}
t0 = time.time()
for n, cand in enumerate(ids):
    set_entry(cand)
    got, tf = proof(env_side)
    results[cand] = {"got": got, "tf": tf}
    if n % 50 == 0:
        json.dump(results, open(f"{D}/sweep-4096x512x4096.json", "w"))
        best = max(((v["tf"] or 0, k) for k, v in results.items()))
        print(f"[hb] sweep {n}/{len(ids)} {time.time()-t0:.0f}s best={best[1]}@{best[0]:.1f}TF", flush=True)
json.dump(results, open(f"{D}/sweep-4096x512x4096.json", "w"))
ranked = sorted(((v["tf"] or 0, k) for k, v in results.items()), reverse=True)
print("TOP10:", [(k, round(t, 1)) for t, k in ranked[:10]], flush=True)
dtf = results.get(TARGET, {}).get("tf")
best_idx, best_tf = ranked[0][1], ranked[0][0]
print(f"default {TARGET} sweep tf={dtf}; best {best_idx}@{best_tf:.1f}", flush=True)
if dtf and best_tf / dtf >= 1.05 and best_idx != TARGET:
    A, B = [], []
    for r in range(6):
        set_entry(TARGET); _, t = proof(env_side, iters="40", passes="2"); A.append(t)
        set_entry(best_idx); _, t = proof(env_side, iters="40", passes="2"); B.append(t)
        print(f"[hb] AB round {r}: default={A[-1]} winner={B[-1]}", flush=True)
    medA, medB = statistics.median(A), statistics.median(B)
    print(f"AB: default median {medA:.1f} winner median {medB:.1f} ratio {medB/medA:.3f}", flush=True)
    if medB / medA >= 1.05:
        path = f"{OVERRIDE}/{fname}"
        bak = f"{D}/override-backup-{fname}"
        if not os.path.exists(bak): subprocess.run(["cp", path, bak], check=True)
        odata = load(path)
        orows = odata["library"]["rows"]
        obr = max(range(len(orows)), key=lambda i: len((orows[i].get("library") or {}).get("table") or []))
        otbl = orows[obr]["library"]["table"]
        hit = [e for e in otbl if e.get("key") == KEY]
        if hit:
            for e in hit: e["index"] = best_idx
        else:
            otbl.append({"key": KEY, "index": best_idx})
        with open(path, "wb") as f: f.write(msgpack.packb(odata, use_bin_type=True))
        print(f"INSTALLED {fname} row {obr}: {KEY} -> {best_idx}", flush=True)
        oi, otf = proof({"HIPBLASLT_TENSILE_LIBPATH": OVERRIDE})
        print(f"VERIFY under override: default now {oi} tf={otf}", flush=True)
else:
    print("SWEEP VERDICT 4096 512 4096: default within 5% of file best - healthy", flush=True)
print("B16B DRIVER DONE", flush=True)
'''
open("/tmp/b16b_driver.py", "w").write(DRIVER)
rc, o = run("python3 /tmp/b16b_driver.py", timeout=6600)
out(o[-2600:])
out("B16B DONE")
