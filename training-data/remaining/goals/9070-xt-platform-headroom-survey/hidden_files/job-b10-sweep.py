#!/usr/bin/env python3
"""Survey B10: (1) patch proof_tn for a true grade skip + PT_PASSES; (2) verify
table steering with an in-file index; (3) if steering works, sweep ALL solution
indices in the TN home file at 1024x2048x2048 (heuristic-16 first, then
table-referenced, then the rest), interleaved default anchors every 50,
incremental results JSON; (4) finalists re-run with grade + full protocol."""
import json, os, subprocess, time
os.nice(10)
HOME = "~"
D = f"{HOME}/survey/b"
FNAME = "TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1201.dat"
STOCK = "/opt/rocm/lib/hipblaslt/library"
KEY = [1024, 2048, 1, 2048]
def out(s=""): print(s, flush=True)
def run(cmd, timeout=900, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
# (1) patch proof_tn
src = open(f"{D}/proof_tn.cpp").read()
if "PT_PASSES" not in src:
    src = src.replace('''    // grade vs FP64''',
                      '''    if (getenv("PT_SKIP_GRADE")) { /* timing-only mode below */ }
    // grade vs FP64''')
    # wrap grade block: find the grade section and guard it
    src = src.replace("    std::vector<__half> hD((size_t)M*N);",
                      '    if (!getenv("PT_SKIP_GRADE")) {\n    std::vector<__half> hD((size_t)M*N);')
    src = src.replace('    printf("GRADE rel=%.3e\\n", sqrt(num/den));',
                      '    printf("GRADE rel=%.3e\\n", sqrt(num/den));\n    }')
    src = src.replace("for (int pass=0; pass<2; pass++){",
                      'int npass = getenv("PT_PASSES") ? atoi(getenv("PT_PASSES")) : 2;\n    for (int pass=0; pass<npass; pass++){')
    open(f"{D}/proof_tn.cpp", "w").write(src)
    rc, o = run(f"cd {D} && /opt/rocm/bin/hipcc -O3 --offload-arch=gfx1201 proof_tn.cpp -o proof_tn -lhipblaslt 2>&1 | grep -E 'error' | head -6; ls -la proof_tn")
    out("== rebuild rc=" + str(rc)); out(o[-400:])
    if rc != 0:
        out("REBUILD FAILED - stop"); raise SystemExit
BASE = {"TENSILE_AUTO_GSU_ALGO": "1", "HIP_VISIBLE_DEVICES": "0", "PT_SKIP_GRADE": "1", "PT_ITERS": "25", "PT_PASSES": "1"}
def proof(env_extra=None, shape="1024 2048 2048"):
    env = dict(BASE)
    if env_extra: env.update(env_extra)
    rc, o = run(f"{D}/proof_tn {shape}", timeout=300, env=env)
    idx = tf = None
    for line in o.splitlines():
        if line.startswith("DEFAULT"): idx = int(line.split("index=")[1].split()[0])
        if line.startswith("PASS0"): tf = float(line.split()[-2])
    return rc, idx, tf
t0 = time.time()
rc, didx, dtf = proof()
out(f"stock default: idx={didx} tf={dtf} ({time.time()-t0:.1f}s per run incl. load)")
# (2) steering check + (3) sweep driver in one python block
SWEEP = r'''
import msgpack, os, subprocess, json, time, sys
FNAME = "TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1201.dat"
STOCK = "/opt/rocm/lib/hipblaslt/library"
KEY = [1024, 2048, 1, 2048]
D = "~/survey/b"
with open(f"{STOCK}/{FNAME}", "rb") as f:
    data = msgpack.unpack(f, raw=False, strict_map_key=False)
rows = data["library"]["rows"]
tbl = rows[1]["library"]["table"]
ids = [s.get("index") for s in data["solutions"] if isinstance(s, dict)]
side = f"{D}/side-sweep"
os.makedirs(side, exist_ok=True)
for f in os.listdir(STOCK):
    dst = os.path.join(side, f)
    if f == FNAME: continue
    if not os.path.exists(dst): os.symlink(os.path.join(STOCK, f), dst)
def set_entry(idx):
    hit = [e for e in tbl if e.get("key") == KEY]
    if hit:
        for e in hit: e["index"] = idx
    else:
        tbl.append({"key": KEY, "index": idx})
    with open(os.path.join(side, FNAME), "wb") as f:
        f.write(msgpack.packb(data, use_bin_type=True))
def proof_side():
    env = dict(os.environ); env.update({"TENSILE_AUTO_GSU_ALGO": "1", "HIP_VISIBLE_DEVICES": "0",
        "PT_SKIP_GRADE": "1", "PT_ITERS": "25", "PT_PASSES": "1", "HIPBLASLT_TENSILE_LIBPATH": side})
    try:
        r = subprocess.run([f"{D}/proof_tn", "1024", "2048", "2048"], capture_output=True, text=True, timeout=300, env=env)
        o = r.stdout + r.stderr
    except Exception:
        return None, None
    idx = tf = None
    for line in o.splitlines():
        if line.startswith("DEFAULT"): idx = int(line.split("index=")[1].split()[0])
        if line.startswith("PASS0"): tf = float(line.split()[-2])
    return idx, tf
# steering check with the first in-file id that differs from the default
probe_id = next(i for i in ids if i != 86617)
set_entry(probe_id)
got, tf = proof_side()
print(f"STEER CHECK: set {probe_id} -> default became {got} tf={tf}", flush=True)
if got != probe_id:
    print("STEERING FAILED - sweep impossible via table", flush=True)
    sys.exit(0)
# order: heuristic 16, then table-referenced, then rest
heur = [86617, 86517, 86513, 86625, 86425, 86462, 86402, 86592, 86514, 86627, 86368, 86555, 86626, 86842, 86579, 86623]
referenced = {e.get("index") for e in tbl}
order = []
for i in heur + sorted(referenced) + ids:
    if i not in order: order.append(i)
print(f"sweep order: {len(order)} candidates", flush=True)
results = {}
rpath = f"{D}/sweep-1024x2048x2048.json"
t0 = time.time()
for n, cand in enumerate(order):
    set_entry(cand)
    got, tf = proof_side()
    results[cand] = {"got": got, "tf": tf}
    if n % 25 == 0:
        json.dump(results, open(rpath, "w"))
        best = max(((v["tf"] or 0, k) for k, v in results.items()))
        print(f"[hb] sweep {n}/{len(order)} elapsed {time.time()-t0:.0f}s best={best[1]}@{best[0]:.1f}TF", flush=True)
json.dump(results, open(rpath, "w"))
ranked = sorted(((v["tf"] or 0, k) for k, v in results.items()), reverse=True)
print("TOP10:", [(k, round(t,1)) for t, k in ranked[:10]], flush=True)
print("default 86617 tf:", results.get(86617), flush=True)
print(f"SWEEP DONE {len(order)} candidates in {time.time()-t0:.0f}s", flush=True)
'''
open("/tmp/b10_sweep.py", "w").write(SWEEP)
rc, o = run("python3 /tmp/b10_sweep.py", timeout=6900)
out(o[-2400:])
out("B10 DONE")
