#!/usr/bin/env python3
"""Lane 3: S4 reversed-order A/B - is 87617's ~1.5% real or a B-slot bias?
Pairs run in both orientations, 21 rounds."""
import json, os, subprocess
os.nice(10)
WORK = "~/hunt-picks"
def out(s=""): print(s, flush=True)
def run(cmd, timeout=1800):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=WORK,
                       env=dict(os.environ, TENSILE_AUTO_GSU_ALGO="1"))
    return (p.stdout or "") + (p.stderr or "")
def ab(a, b, iters=30, reps=21):
    o = run(f"TENSILE_AUTO_GSU_ALGO=1 ./roc_gemm3 11008 512 4096 N N {iters} {reps} {b} {a} ab")
    line = [l for l in o.splitlines() if l.startswith("AB ")]
    out(line[0] if line else "AB FAIL " + o[-200:])
    return line[0] if line else ""
res = {}
res["A87617_B0"] = ab(87617, 0)       # if position bias: ratio <1 now
res["A0_B87617"] = ab(0, 87617)       # repeat of original orientation
res["A87617_B88787"] = ab(87617, 88787)
res["A88787_B87617"] = ab(88787, 87617)
json.dump(res, open(f"{WORK}/ab-s4-reversed.json", "w"), indent=1)
out("S4 REVERSED DONE")
