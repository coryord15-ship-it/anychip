#!/usr/bin/env python3
"""Dat recon 6: (a) dump the M=1024 and M=2048 key sets in the two
Ailk_Bljk tables — AMD's root cause says M<=1024 rows carry no
N>1024 entries; (b) names of solutions 86120/85943; (c) run the
screen tool at 1024@2048 with selection tracing and grep the trace.
"""
import subprocess, os

WORK = "~/joe-link/gap-probe"
PYLIBS = os.path.join(WORK, "pylibs")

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

probe = r'''
import msgpack
FILES = {
    "BIAS_HH_Ailk_Bljk": "/opt/rocm/lib/hipblaslt/library/TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.dat",
    "UA_HS_Ailk_Bljk": "/opt/rocm/lib/hipblaslt/library/TensileLibrary_HH_SH_HA_UA_Type_HS_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.dat",
}
for tag, path in FILES.items():
    with open(path, "rb") as fh:
        data = msgpack.unpack(fh, raw=False, strict_map_key=False)
    for s in data["solutions"]:
        if s.get("index") in (86120, 85943):
            print(tag, "solution", s["index"], "=", s["name"][:110])
    table = data["library"]["rows"][0]["library"]["table"]
    print(tag, "table entries:", len(table))
    for M in (1024, 2048, 512):
        keys = sorted(e["key"] for e in table if e["key"][0] == M)
        ns = sorted(set(k[1] for k in keys))
        print(f" {tag} M={M}: {len(keys)} entries, N values={ns[:20]}")
    exact = [e for e in table if e["key"] == [1024, 2048, 1, 2048]]
    print(" ", tag, "exact [1024,2048,1,2048]:", exact)
'''
with open(os.path.join(WORK, "dat_probe6.py"), "w") as f:
    f.write(probe)
print(run("python3 dat_probe6.py", 900, extra_env={"PYTHONPATH": PYLIBS}), flush=True)
print(run("./screen1201 1024 2048 2048 > trace.txt 2>&1; grep -ciE 'trace|grid|match' trace.txt; "
          "grep -iE 'Cijk.*HHS|86120|85943' trace.txt | head -5; wc -l trace.txt", 600,
          extra_env={"HIPBLASLT_LOG_LEVEL": "31", "TENSILE_SOLUTION_SELECTION_TRACE": "1"}), flush=True)
print("DONE_DAT_RECON6", flush=True)
