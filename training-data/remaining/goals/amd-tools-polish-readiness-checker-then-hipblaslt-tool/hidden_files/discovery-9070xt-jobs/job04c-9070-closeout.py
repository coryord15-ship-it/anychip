#!/usr/bin/env python3
"""Discovery 9070XT - job 4c: close job04's open threads.
1) Full heuristic algo lists at the grid shape for fp16 and fp8e4m3
   (stock pick vs best-in-list). 2) tf32 cell with full stdout (why
   tf=-1). 3) fp64 C file max-abs-diff vs the anchor (verify the
   exact-0.0 error)."""
import base64, os, subprocess, sys, time
try:
    import numpy as np
except ImportError:
    if os.environ.get("DISCOVERY_REEXEC") != "1":
        os.environ["DISCOVERY_REEXEC"] = "1"
        os.execv("/usr/bin/python3", ["/usr/bin/python3", os.path.abspath(__file__)])
    raise

def hb(msg):
    print(f"[hb {time.strftime('%H:%M:%S')}] {msg}", flush=True)

def run(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True)

for pat in ("llama-serve[r]", "ggml-rpc-serve[r]", "llama-benc[h]", "llama-cli"):
    run(f"pkill -f '{pat}'")

OUT = "~/discovery-9070xt"
OPS = OUT + "/operands"
PROBE = OUT + "/probe1201"
ENV = "LD_LIBRARY_PATH=/opt/rocm/lib "

r = run(ENV + PROBE + f" --mode grid --dtype fp16 --a {OPS}/A_fp16.bin --b {OPS}/B_fp16.bin --c {OPS}/C_tmp.bin --list-algos 1")
tfs = []
for line in r.stdout.splitlines():
    if line.startswith("ALGO"):
        p = line.split()
        tfs.append((int(p[1]), float(p[3].split("=")[1])))
hb(f"FP16 grid-2048 algos: stock(algo0)={tfs[0][1]} best={max(tfs, key=lambda x: x[1])} n={len(tfs)}")
hb("FP16 all: " + " ".join(f"{i}:{t:.1f}" for i, t in tfs))

r = run(ENV + PROBE + f" --mode grid --dtype fp8e4m3 --a {OPS}/A_fp8e4m3.bin --b {OPS}/B_fp8e4m3.bin --c {OPS}/C_tmp.bin --list-algos 1 --ascale 0.0000001 --bscale 0.0000001")
# note: scales don't affect timing; use unit-ish small scales to avoid overflow paths
tfs = []
for line in r.stdout.splitlines():
    if line.startswith("ALGO"):
        p = line.split()
        tfs.append((int(p[1]), float(p[3].split("=")[1])))
if tfs:
    hb(f"FP8E4M3 grid-2048 algos: stock(algo0)={tfs[0][1]} best={max(tfs, key=lambda x: x[1])} n={len(tfs)}")
    hb("FP8 all: " + " ".join(f"{i}:{t:.1f}" for i, t in tfs))
else:
    hb("FP8 list-algos produced no ALGO lines; raw: " + r.stdout[-500:])

r = run(ENV + PROBE + f" --mode tf32 --a {OPS}/A_fp32.bin --b {OPS}/B_fp32.bin --c {OPS}/C_tf32.bin --reps 5")
hb("TF32 full output:\n" + r.stdout.strip()[-1200:] + r.stderr.strip()[-300:])

CREF = np.load(OUT + "/Cref2048.npy")
C64 = np.fromfile(OPS + "/C_fp64.bin", dtype=np.float64).reshape(2048, 2048).T
hb(f"FP64 C vs anchor: max_abs_diff={np.max(np.abs(C64 - CREF)):.3e} "
   f"rel_rms={np.sqrt(np.sum((C64-CREF)**2))/np.sqrt(np.sum(CREF**2)):.3e}")
hb("JOB4C DONE")
