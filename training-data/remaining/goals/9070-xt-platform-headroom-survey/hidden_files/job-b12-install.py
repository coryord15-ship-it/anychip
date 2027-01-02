#!/usr/bin/env python3
"""Survey B12: (1) resolve the 512x4096x4096 spot-check — get heur-5's index,
find its home file, interleaved A/B vs the stock default; (2) install the
confirmed TN entries into ~/hipblaslt-override (flagship 1024x2048x2048 ->
86425, plus the 4096 entry if confirmed); (3) verify in place: proof_tn under
the override, torch nn.Linear A/B (stock-bundled vs override env), NN control
via proof1201c."""
import os, statistics, subprocess, textwrap
os.nice(10)
HOME = "~"
D = f"{HOME}/survey/b"
STOCK = "/opt/rocm/lib/hipblaslt/library"
OVERRIDE = f"{HOME}/hipblaslt-override/library"
VENV = f"{HOME}/torch1201-venv/bin/python"
def out(s=""): print(s, flush=True)
def run(cmd, timeout=1200, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
DRIVER = r'''
import msgpack, os, subprocess, statistics, sys, glob
D = "~/survey/b"
STOCK = "/opt/rocm/lib/hipblaslt/library"
OVERRIDE = "~/hipblaslt-override/library"
def proof(shape, env_extra=None, graded=False):
    env = dict(os.environ); env.update({"TENSILE_AUTO_GSU_ALGO": "1", "HIP_VISIBLE_DEVICES": "0"})
    if graded: env.pop("PT_SKIP_GRADE", None)
    else: env.update({"PT_SKIP_GRADE": "1", "PT_ITERS": "50", "PT_PASSES": "2"})
    if env_extra: env.update(env_extra)
    r = subprocess.run([f"{D}/proof_tn"] + shape.split(), capture_output=True, text=True, timeout=600, env=env)
    o = r.stdout + r.stderr
    idx = tf = grade = None; heur = {}
    for line in o.splitlines():
        if line.startswith("HEUR "): heur[int(line.split()[1])] = int(line.split("index=")[1].split()[0])
        if line.startswith("DEFAULT"): idx = int(line.split("index=")[1].split()[0])
        if line.startswith("PASS1"): tf = float(line.split()[-2])
        if line.startswith("GRADE"): grade = line.split("=")[1]
    return idx, tf, grade, heur
# --- (1) 512x4096x4096: identify heur-5 index + home file
didx, dtf, _, heur = proof("512 4096 4096")
win = heur.get(5)
print(f"4096 shape: default {didx} tf={dtf}; heur5 index={win}", flush=True)
def find_home(index):
    for path in sorted(glob.glob(f"{STOCK}/TensileLibrary_HH_HH_HA_*_gfx1201.dat")):
        try:
            with open(path, "rb") as f: data = msgpack.unpack(f, raw=False, strict_map_key=False)
        except Exception: continue
        ids = {s.get("index") for s in data.get("solutions") or [] if isinstance(s, dict)}
        if index not in ids: continue
        rows = (data.get("library") or {}).get("rows") or []
        sizes = [len((r.get("library") or {}).get("table") or []) for r in rows]
        if max(sizes or [0]) > 100:
            return os.path.basename(path), data, sizes.index(max(sizes))
    return None, None, None
def make_side(fname, data, row_i, key, idx, name):
    tbl = data["library"]["rows"][row_i]["library"]["table"]
    hit = [e for e in tbl if e.get("key") == key]
    if hit:
        for e in hit: e["index"] = idx
    else:
        tbl.append({"key": key, "index": idx})
    side = f"{D}/{name}"
    os.makedirs(side, exist_ok=True)
    for f in os.listdir(STOCK):
        dst = os.path.join(side, f)
        if f == fname: continue
        if not os.path.exists(dst): os.symlink(os.path.join(STOCK, f), dst)
    with open(os.path.join(side, fname), "wb") as f:
        f.write(msgpack.packb(data, use_bin_type=True))
    return side
KEY2 = [512, 4096, 1, 4096]
fname2, data2, row2 = find_home(win)
print(f"4096 winner home: {fname2} row {row2}", flush=True)
win4096 = None
if fname2:
    sideW = make_side(fname2, data2, row2, KEY2, win, "side-win4096")
    A, B = [], []
    for r in range(6):
        _, t, _, _ = proof("512 4096 4096"); A.append(t)
        _, t, g, _ = proof("512 4096 4096", {"HIPBLASLT_TENSILE_LIBPATH": sideW}, graded=(r == 0)); B.append(t)
        print(f"[hb] 4096 round {r}: stock={A[-1]} win={B[-1]} grade={g}", flush=True)
    medA, medB = statistics.median(A), statistics.median(B)
    print(f"AB4096 stock median {medA:.1f} winner median {medB:.1f} ratio {medB/medA:.3f}", flush=True)
    if medB / medA >= 1.05: win4096 = (fname2, row2, KEY2, win)
print("WIN4096:", win4096, flush=True)
# --- (2) install into the override
TN = "TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1201.dat"
def install(fname, key, idx):
    path = f"{OVERRIDE}/{fname}"
    bak = f"{D}/override-backup-{fname}"
    if not os.path.exists(bak):
        subprocess.run(["cp", path, bak], check=True)
    with open(path, "rb") as f: data = msgpack.unpack(f, raw=False, strict_map_key=False)
    rows = data["library"]["rows"]
    big = max(range(len(rows)), key=lambda i: len((rows[i].get("library") or {}).get("table") or []))
    tbl = rows[big]["library"]["table"]
    hit = [e for e in tbl if e.get("key") == key]
    if hit:
        for e in hit: e["index"] = idx
    else:
        tbl.append({"key": key, "index": idx})
    with open(path, "wb") as f: f.write(msgpack.packb(data, use_bin_type=True))
    print(f"INSTALLED {fname} row {big}: {key} -> {idx}", flush=True)
install(TN, [1024, 2048, 1, 2048], 86425)
if win4096:
    install(win4096[0], win4096[2], win4096[3])
print("INSTALL DONE", flush=True)
'''
open("/tmp/b12_driver.py", "w").write(DRIVER)
rc, o = run("python3 /tmp/b12_driver.py", timeout=3000)
out("== A/B 4096 + install"); out(o[-1800:])
# (3) verify in place
env = {"TENSILE_AUTO_GSU_ALGO": "1", "HIP_VISIBLE_DEVICES": "0", "HIPBLASLT_TENSILE_LIBPATH": OVERRIDE, "PT_SKIP_GRADE": "1", "PT_ITERS": "30", "PT_PASSES": "1"}
rc, o = run(f"{D}/proof_tn 1024 2048 2048", timeout=600, env=env)
out("== proof_tn under OVERRIDE (expect index 86425)"); out(o[-350:])
rc, o = run(f"{HOME}/joe-link/gap-probe/proof1201c 1024 2048 2048", timeout=600, env={"TENSILE_AUTO_GSU_ALGO": "1", "HIP_VISIBLE_DEVICES": "0", "HIPBLASLT_TENSILE_LIBPATH": OVERRIDE})
out("== NN control proof1201c under OVERRIDE (expect Dec 11 winner a04f0100...)"); out(o[-350:])
TORCH = textwrap.dedent("""
    import torch, statistics
    for (M, N, K) in [(1024, 2048, 2048), (512, 4096, 4096)]:
        x = torch.randn(M, K, device="cuda", dtype=torch.float16)
        lin = torch.nn.Linear(K, N, bias=False, device="cuda", dtype=torch.float16)
        for _ in range(8): _ = lin(x)
        torch.cuda.synchronize()
        ts = []
        for _ in range(5):
            s = torch.cuda.Event(enable_timing=True); e2 = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(30): _ = lin(x)
            e2.record(); torch.cuda.synchronize()
            ts.append(s.elapsed_time(e2) / 30)
        med = statistics.median(ts)
        print(f"TORCH {M}x{N}x{K}: {2*M*N*K/med/1e9:.1f} TF")
""")
open("/tmp/b12_torch.py", "w").write(TORCH)
for label, extra in [("BUNDLED-STOCK", {}), ("OVERRIDE", {"HIPBLASLT_TENSILE_LIBPATH": OVERRIDE})]:
    env2 = {"TENSILE_AUTO_GSU_ALGO": "1", "HIP_VISIBLE_DEVICES": "0"}; env2.update(extra)
    rc, o = run(f"{VENV} /tmp/b12_torch.py 2>&1 | grep TORCH", timeout=900, env=env2)
    out(f"== torch {label}: {o.strip()}")
out("B12 DONE")
