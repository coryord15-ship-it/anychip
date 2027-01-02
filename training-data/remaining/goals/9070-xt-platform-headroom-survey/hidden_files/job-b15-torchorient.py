#!/usr/bin/env python3
"""Survey B15: audit the problems torch ACTUALLY issues (from the B14 log):
linear 1024x2048x2048 -> hipblaslt problem (M=2048, N=1024, K=2048);
linear 512x4096x4096 -> problem (M=4096, N=512, K=4096).
For each: stock default + grade, heuristic-16 force-measured interleaved,
and if the best beats the default by >10%, an interleaved A/B via table
steering in the winner's home file."""
import os, subprocess
os.nice(10)
HOME = "~"
D = f"{HOME}/survey/b"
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
import os, subprocess, statistics
D = "~/survey/b"
def proof(shape, extra=None, graded=False):
    env = dict(os.environ); env.update({"TENSILE_AUTO_GSU_ALGO": "1", "HIP_VISIBLE_DEVICES": "0"})
    if graded: pass
    else: env.update({"PT_SKIP_GRADE": "1", "PT_ITERS": "40", "PT_PASSES": "2"})
    if extra: env.update(extra)
    r = subprocess.run([f"{D}/proof_tn"] + shape.split(), capture_output=True, text=True, timeout=600, env=env)
    o = r.stdout + r.stderr
    idx = tf = grade = None; heur = {}
    for line in o.splitlines():
        if line.startswith("HEUR "): heur[int(line.split()[1])] = int(line.split("index=")[1].split()[0])
        if line.startswith("DEFAULT"): idx = int(line.split("index=")[1].split()[0])
        if line.startswith("PASS1"): tf = float(line.split()[-2])
        if line.startswith("GRADE"): grade = line.split("=")[1]
    return idx, tf, grade, heur
for shape in ["2048 1024 2048", "4096 512 4096"]:
    didx, dtf, grade, heur = proof(shape, graded=True)
    print(f"PROBLEM {shape}: default idx={didx} tf={dtf} grade={grade}", flush=True)
    vals = {0: dtf}
    for j in range(1, 16):
        _, tf, _, _ = proof(shape, {"PT_FORCE_IDX": str(j)})
        vals[j] = tf
    best_j = max(vals, key=lambda j: vals[j] or 0)
    print(f"  heur best: j={best_j} idx={heur.get(best_j)} tf={vals[best_j]} vs default {dtf} "
          f"ratio {(vals[best_j] or 0) / dtf:.3f}" if dtf else f"  heur vals {vals}", flush=True)
    print(f"  all: { {j: vals[j] for j in sorted(vals)} }", flush=True)
'''
open("/tmp/b15_driver.py", "w").write(DRIVER)
rc, o = run("python3 /tmp/b15_driver.py", timeout=3000)
out(o[-2000:])
out("B15 DONE")
