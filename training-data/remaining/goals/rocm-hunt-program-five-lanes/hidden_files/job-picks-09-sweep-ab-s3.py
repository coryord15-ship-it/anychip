#!/usr/bin/env python3
"""Lane 3: S3 decode shape (NN 4096x16x4096) sweep + interleaved A/B of top-3."""
import json, os, subprocess, time
os.nice(10)
WORK = "~/hunt-picks"
def out(s=""): print(s, flush=True)
def run(cmd, timeout=3600):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=WORK,
                       env=dict(os.environ, TENSILE_AUTO_GSU_ALGO="1"))
    return (p.stdout or "") + (p.stderr or "")
txt = run("TENSILE_AUTO_GSU_ALGO=1 ./roc_gemm3 4096 16 4096 N N 200 1 0 0 sweep")
open(f"{WORK}/sweep-s3.txt", "w").write(txt)
rows = []
for line in txt.splitlines():
    if line.startswith("SWEEP idx="):
        parts = line.split(); idx = int(parts[1].split("=")[1])
        rows.append((idx, -1 if "ERR" in line else float(parts[2].split("=")[1])))
d = dict(rows); out(f"S3 rows={len(rows)} default(0) TF={d.get(0)} forced88787 TF={d.get(88787)}")
rows.sort(key=lambda r: -r[1]); out("TOP8: " + ", ".join(f"{i}:{t}" for i, t in rows[:8]))
json.dump({"rows": rows}, open(f"{WORK}/sweep-s3.json", "w"), indent=1)
def ab(a, b, iters=500, reps=11):
    o = run(f"TENSILE_AUTO_GSU_ALGO=1 ./roc_gemm3 4096 16 4096 N N {iters} {reps} {b} {a} ab", timeout=1800)
    line = [l for l in o.splitlines() if l.startswith("AB ")]
    out(line[0] if line else "AB FAIL " + o[-200:])
    return line[0] if line else ""
res = {}
for idx, _ in rows[:3]:
    if idx != 0: res[f"0_vs_{idx}"] = ab(0, idx)
res["0_vs_88787"] = ab(0, 88787)
json.dump(res, open(f"{WORK}/ab-s3.json", "w"), indent=1)
out("S3 DONE")
