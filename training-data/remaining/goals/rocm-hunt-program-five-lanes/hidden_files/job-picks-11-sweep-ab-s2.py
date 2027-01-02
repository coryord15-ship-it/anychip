#!/usr/bin/env python3
"""Lane 3: S2 TN shape (4096x512x4096 T,N) sweep + A/B top-3; plus S4 forced-vs-forced tiebreak."""
import json, os, subprocess
os.nice(10)
WORK = "~/hunt-picks"
def out(s=""): print(s, flush=True)
def run(cmd, timeout=3600):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=WORK,
                       env=dict(os.environ, TENSILE_AUTO_GSU_ALGO="1"))
    return (p.stdout or "") + (p.stderr or "")
txt = run("TENSILE_AUTO_GSU_ALGO=1 ./roc_gemm3 4096 512 4096 T N 10 1 0 0 sweep")
open(f"{WORK}/sweep-s2.txt", "w").write(txt)
rows = []
for line in txt.splitlines():
    if line.startswith("SWEEP idx="):
        parts = line.split(); idx = int(parts[1].split("=")[1])
        rows.append((idx, -1 if "ERR" in line else float(parts[2].split("=")[1])))
d = dict(rows); out(f"S2 rows={len(rows)} default(0) TF={d.get(0)} first-listed 88789 TF={d.get(88789)} 88788 TF={d.get(88788)}")
rows.sort(key=lambda r: -r[1]); out("TOP8: " + ", ".join(f"{i}:{t}" for i, t in rows[:8]))
json.dump({"rows": rows}, open(f"{WORK}/sweep-s2.json", "w"), indent=1)
def ab(shape, a, b, iters, reps):
    o = run(f"TENSILE_AUTO_GSU_ALGO=1 ./roc_gemm3 {shape} {iters} {reps} {b} {a} ab", timeout=1800)
    line = [l for l in o.splitlines() if l.startswith("AB ")]
    out(line[0] if line else "AB FAIL " + o[-200:])
    return line[0] if line else ""
res = {}
for idx, _ in rows[:3]:
    if idx != 0: res[f"s2_0_vs_{idx}"] = ab("4096 512 4096 T N", 0, idx, 30, 13)
res["s2_0_vs_88789"] = ab("4096 512 4096 T N", 0, 88789, 30, 13)
res["s4_88787_vs_87617"] = ab("11008 512 4096 N N", 88787, 87617, 30, 13)
json.dump(res, open(f"{WORK}/ab-s2.json", "w"), indent=1)
out("S2 DONE")
