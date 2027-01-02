#!/usr/bin/env python3
"""Lane 3 step 5 (S1): interleaved A/B - default(0) vs top sweep challengers,
plus sanity pair 0 vs 88787. iters=50/block, 15 rounds."""
import json, os, subprocess, time
os.nice(10)
HOME = "~"; WORK = f"{HOME}/hunt-picks"
PH = f"{HOME}/joe-link/hunt-picks-phases.json"
def out(s=""): print(s, flush=True)
def flip(idx, state, note=None):
    try:
        d = json.load(open(PH)); d["items"][idx]["state"] = state
        if note is not None: d["items"][idx]["note"] = note
        d["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(PH, "w"), indent=1)
    except Exception as e: out(f"flip fail: {e!r}")
flip(4, "running", "A/B running: S1 challengers vs default, interleaved.")
def ab(a, b, iters=50, reps=15):
    p = subprocess.run(f"TENSILE_AUTO_GSU_ALGO=1 ./roc_gemm3 2048 2048 2048 N N {iters} {reps} {b} {a} ab",
                       shell=True, capture_output=True, text=True, timeout=1800, cwd=WORK,
                       env=dict(os.environ, TENSILE_AUTO_GSU_ALGO="1"))
    o = (p.stdout or "") + (p.stderr or "")
    line = [l for l in o.splitlines() if l.startswith("AB ")]
    out(line[0] if line else "AB FAIL: " + o[-300:])
    return line[0] if line else ""
res = {}
res["0_vs_88787"] = ab(0, 88787)
res["0_vs_87621"] = ab(0, 87621)
res["0_vs_87624"] = ab(0, 87624)
res["0_vs_87707"] = ab(0, 87707)
json.dump(res, open(f"{WORK}/ab-s1.json", "w"), indent=1)
out("AB S1 DONE")
