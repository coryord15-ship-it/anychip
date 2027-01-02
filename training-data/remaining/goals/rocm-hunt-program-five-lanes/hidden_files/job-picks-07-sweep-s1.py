#!/usr/bin/env python3
"""Lane 3 step 4 (S1): sequential sweep of all 407 enumerated solutions at
NN 2048x2048x2048. Candidate generation only. Full table saved on box."""
import json, os, subprocess, time
os.nice(10)
HOME = "~"; WORK = f"{HOME}/hunt-picks"
PH = f"{HOME}/joe-link/hunt-picks-phases.json"
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def flip(idx, state, note=None):
    try:
        d = json.load(open(PH)); d["items"][idx]["state"] = state
        if note is not None: d["items"][idx]["note"] = note
        d["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(PH, "w"), indent=1)
    except Exception as e: out(f"flip fail: {e!r}")
flip(3, "running", "Sweep running: S1 NN 2048^3 first (407 candidates).")
t0 = time.time()
p = subprocess.run("TENSILE_AUTO_GSU_ALGO=1 ./roc_gemm3 2048 2048 2048 N N 10 1 0 0 sweep",
                   shell=True, capture_output=True, text=True, timeout=3600, cwd=WORK,
                   env=dict(os.environ, TENSILE_AUTO_GSU_ALGO="1"))
txt = (p.stdout or "") + (p.stderr or "")
open(f"{WORK}/sweep-s1.txt", "w").write(txt)
rows = []
for line in txt.splitlines():
    if line.startswith("SWEEP idx="):
        parts = line.split()
        idx = int(parts[1].split("=")[1])
        if "ERR" in line: rows.append((idx, -1)); continue
        tf = float(parts[2].split("=")[1]); rows.append((idx, tf))
dflt = dict(rows).get(0)
out(f"sweep wall {time.time()-t0:.0f}s, {len(rows)} rows, default(0) TF={dflt}")
rows.sort(key=lambda r: -r[1])
out("TOP 12:")
for idx, tf in rows[:12]: out(f"  idx={idx} TF={tf}")
out(f"default idx=88787 TF={dict(rows).get(88787)}")
json.dump({"shape": "S1 NN 2048x2048x2048", "rows": rows, "default_tf": dflt},
          open(f"{WORK}/sweep-s1.json", "w"), indent=1)
flip(2, "done", f"Baseline: default pick = solution 88787 at S1 (first-listed enum index; forcing it reproduces the exact default kernel name, rocprof-verified). Baselines for all shapes land with their sweeps (same-session).")
out("SWEEP S1 DONE")
