#!/usr/bin/env python3
"""Survey B16: full-file sweeps at the two TORCH-orientation keys —
problem (2048,1024,2048) key [2048,1024,1,2048] (stock default 86356) and
problem (4096,512,4096) key [4096,512,1,4096] (stock default 87169).
Per shape: find home file by the default index, sweep every solution in it,
and if best/default >= 1.05, run an interleaved A/B and install the winner
into ~/hipblaslt-override (verified under the override after)."""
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
def load(path):
    with open(path, "rb") as f: return msgpack.unpack(f, raw=False, strict_map_key=False)
def big_row(data):
    rows = (data.get("library") or {}).get("rows") or []
    return max(range(len(rows)), key=lambda i: len((rows[i].get("library") or {}).get("table") or []))
def find_home(index):
    for path in sorted(glob.glob(f"{STOCK}/TensileLibrary_HH_HH_HA_*_gfx1201.dat")):
        try: data = load(path)
        except Exception: continue
        ids = {s.get("index") for s in data.get("solutions") or [] if isinstance(s, dict)}
        if index in ids:
            br = big_row(data)
            if len((data["library"]["rows"][br].get("library") or {}).get("table") or []) > 100:
                return os.path.basename(path), data, br
    return None, None, None
def make_side(fname, data, br, name):
    side = f"{D}/{name}"
    os.makedirs(side, exist_ok=True)
    for f in os.listdir(STOCK):
        dst = os.path.join(side, f)
        if f == fname: continue
        if not os.path.exists(dst): os.symlink(os.path.join(STOCK, f), dst)
    return side
def set_entry(data, br, key, idx, path):
    tbl = data["library"]["rows"][br]["library"]["table"]
    hit = [e for e in tbl if e.get("key") == key]
    if hit:
        for e in hit: e["index"] = idx
    else:
        tbl.append({"key": key, "index": idx})
    with open(path, "wb") as f: f.write(msgpack.packb(data, use_bin_type=True))
def proof(shape, env_extra=None, graded=False, iters="25", passes="1"):
    env = dict(os.environ); env.update({"TENSILE_AUTO_GSU_ALGO": "1", "HIP_VISIBLE_DEVICES": "0"})
    if not graded: env.update({"PT_SKIP_GRADE": "1", "PT_ITERS": iters, "PT_PASSES": passes})
    if env_extra: env.update(env_extra)
    r = subprocess.run([f"{D}/proof_tn"] + shape.split(), capture_output=True, text=True, timeout=600, env=env)
    o = r.stdout + r.stderr
    idx = tf = grade = None
    for line in o.splitlines():
        if line.startswith("DEFAULT"): idx = int(line.split("index=")[1].split()[0])
        if line.startswith("PASS0") and tf is None: tf = float(line.split()[-2])
        if line.startswith("PASS1"): tf = float(line.split()[-2])
        if line.startswith("GRADE"): grade = line.split("=")[1]
    return idx, tf, grade
def install(fname, key, idx):
    path = f"{OVERRIDE}/{fname}"
    bak = f"{D}/override-backup-{fname}"
    if not os.path.exists(bak): subprocess.run(["cp", path, bak], check=True)
    data = load(path)
    br = big_row(data)
    tbl = data["library"]["rows"][br]["library"]["table"]
    hit = [e for e in tbl if e.get("key") == key]
    if hit:
        for e in hit: e["index"] = idx
    else:
        tbl.append({"key": key, "index": idx})
    with open(path, "wb") as f: f.write(msgpack.packb(data, use_bin_type=True))
    print(f"INSTALLED {fname} row {br}: {key} -> {idx}", flush=True)
for shape, key, dflt in [("2048 1024 2048", [2048, 1024, 1, 2048], 86356),
                         ("4096 512 4096", [4096, 512, 1, 4096], 87169)]:
    fname, data, br = find_home(dflt)
    print(f"== SWEEP {shape}: home={fname} row={br}", flush=True)
    ids = [s.get("index") for s in data["solutions"] if isinstance(s, dict)]
    side = make_side(fname, data, br, f"side-sweep-{shape.split()[0]}")
    spath = os.path.join(side, fname)
    env_side = {"HIPBLASLT_TENSILE_LIBPATH": side}
    results = {}
    t0 = time.time()
    for n, cand in enumerate(ids):
        set_entry(data, br, key, cand, spath)
        got, tf, _ = proof(shape, env_side)
        results[cand] = {"got": got, "tf": tf}
        if n % 50 == 0:
            json.dump(results, open(f"{D}/sweep-{shape.replace(' ', 'x')}.json", "w"))
            best = max(((v["tf"] or 0, k) for k, v in results.items()))
            print(f"[hb] {shape} sweep {n}/{len(ids)} {time.time()-t0:.0f}s best={best[1]}@{best[0]:.1f}TF", flush=True)
    json.dump(results, open(f"{D}/sweep-{shape.replace(' ', 'x')}.json", "w"))
    ranked = sorted(((v["tf"] or 0, k) for k, v in results.items()), reverse=True)
    print(f"TOP10 {shape}:", [(k, round(t, 1)) for t, k in ranked[:10]], flush=True)
    dtf_sweep = results.get(dflt, {}).get("tf")
    best_idx, best_tf = ranked[0][1], ranked[0][0]
    print(f"default {dflt} sweep tf={dtf_sweep}; best {best_idx}@{best_tf:.1f}", flush=True)
    if dtf_sweep and best_tf / dtf_sweep >= 1.05 and best_idx != dflt:
        set_entry(data, br, key, dflt, spath)
        A, B = [], []
        for r in range(6):
            _, t, _ = proof(shape, env_side, graded=(r == 0), iters="40", passes="2"); A.append(t)
            set_entry(data, br, key, best_idx, spath)
            _, t, g = proof(shape, env_side, graded=(r == 0), iters="40", passes="2"); B.append(t)
            set_entry(data, br, key, dflt, spath)
            print(f"[hb] AB {shape} round {r}: default={A[-1]} winner={B[-1]}", flush=True)
        medA, medB = statistics.median(A), statistics.median(B)
        print(f"AB {shape}: default median {medA:.1f} winner median {medB:.1f} ratio {medB/medA:.3f}", flush=True)
        if medB / medA >= 1.05:
            install(fname, key, best_idx)
            oi, otf, _ = proof(shape, {"HIPBLASLT_TENSILE_LIBPATH": OVERRIDE})
            print(f"VERIFY under override: default now {oi} tf={otf}", flush=True)
    else:
        print(f"SWEEP VERDICT {shape}: default within 5% of file best - healthy", flush=True)
print("B16 DRIVER DONE", flush=True)
'''
open("/tmp/b16_driver.py", "w").write(DRIVER)
rc, o = run("python3 /tmp/b16_driver.py", timeout=6600)
out(o[-2800:])
out("B16 DONE")
