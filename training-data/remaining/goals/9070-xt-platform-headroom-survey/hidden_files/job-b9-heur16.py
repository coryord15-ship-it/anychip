#!/usr/bin/env python3
"""Survey B9: (1) patch proof_tn with PT_FORCE_IDX (force heuristic result j);
(2) measure all 16 heuristic candidates at 1024x2048x2048, interleaved with
default re-runs (clock/contention drift anchor); (3) check whether the Dec 11
NN winner indices exist in the TN home file; (4) mechanism check 2: added
Matching entry (row 1) pointing at an in-file index — does the pick follow?"""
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
# (1) patch proof_tn: PT_FORCE_IDX + print every heuristic index
src = open(f"{D}/proof_tn.cpp").read()
if "PT_FORCE_IDX" not in src:
    src = src.replace('printf("HEURISTIC count=%d\\n", cnt);',
                      'printf("HEURISTIC count=%d\\n", cnt);\n    for (int i=0;i<cnt;i++){ uint32_t ix; memcpy(&ix, &res[i].algo, 4); printf("HEUR %d index=%u ws=%zu\\n", i, ix, res[i].workspaceSize); }')
    src = src.replace("hipblasLtMatmulAlgo_t algo = res[0].algo;",
                      'int fj = getenv("PT_FORCE_IDX") ? atoi(getenv("PT_FORCE_IDX")) : 0;\n    hipblasLtMatmulAlgo_t algo = res[fj].algo;')
    open(f"{D}/proof_tn.cpp", "w").write(src)
    rc, o = run(f"cd {D} && /opt/rocm/bin/hipcc -O3 --offload-arch=gfx1201 proof_tn.cpp -o proof_tn -lhipblaslt 2>&1 | grep -E 'error' | head -5; ls -la proof_tn")
    out("== rebuild rc=" + str(rc)); out(o[-300:])
BASE = {"TENSILE_AUTO_GSU_ALGO": "1", "HIP_VISIBLE_DEVICES": "0", "PT_SKIP_GRADE": "1", "PT_ITERS": "30"}
def proof(extra=None):
    env = dict(BASE)
    if extra: env.update(extra)
    rc, o = run(f"{D}/proof_tn 1024 2048 2048", timeout=600, env=env)
    tf = idx = None
    for line in o.splitlines():
        if line.startswith("DEFAULT"): idx = line.split("index=")[1].split()[0]
        if line.startswith("PASS1"): tf = float(line.split()[-2])
    return rc, idx, tf, o
rc, idx, tf, o = proof()
out(f"default run: rc={rc} idx={idx} tf={tf}")
out("\n".join(l for l in o.splitlines() if l.startswith("HEUR"))[:1200])
results = {}
for j in range(16):
    if j == 0:
        results[0] = tf; continue
    rc, _, tfj, _ = proof({"PT_FORCE_IDX": str(j)})
    results[j] = tfj
    rc2, _, tfd, _ = proof()
    out(f"heur {j}: tf={tfj} (default re-run {tfd}) rc={rc}")
out(f"HEUR RESULTS {results}")
# (3) NN winners membership in TN home file
MEMB = r'''
import msgpack
FNAME = "TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1201.dat"
with open(f"/opt/rocm/lib/hipblaslt/library/{FNAME}", "rb") as f:
    data = msgpack.unpack(f, raw=False, strict_map_key=False)
ids = [s.get("index") for s in data.get("solutions") or [] if isinstance(s, dict)]
print("first ids:", ids[:6])
for w in [85920, 86007, 86010, 87132, 85916, 85967, 85976, 85986, 85989, 86617]:
    print(w, "in file:", w in ids)
'''
open("/tmp/b9_memb.py", "w").write(MEMB)
rc, o = run("python3 /tmp/b9_memb.py", timeout=300)
out("== membership"); out(o[-700:])
out("B9 DONE")
