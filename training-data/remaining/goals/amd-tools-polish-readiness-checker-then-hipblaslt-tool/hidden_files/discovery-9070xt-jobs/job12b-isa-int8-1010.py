#!/usr/bin/env python3
"""Discovery grid - job 12b: 5700 XT int8-dot ISA rows via hgrid.
job12's igrid attempts hit the hipblasLt-1010 heuristic wall (tf=-1,
the same cnt=0 refusal job06 recorded for every Lt mode on the grid
shape). The route that produced the card's int8 registry cell in job06
was the hipblas frontend (hgrid, GemmEx int8, int32 C, scales folded
in-job) - this job remeasures the 5 int8-dot ISA rows that way.
Saves cells_job12b.json."""
import json, os, subprocess, sys, time
try:
    import numpy as np
except ImportError:
    if os.environ.get("DISCOVERY_REEXEC") != "1":
        os.environ["DISCOVERY_REEXEC"] = "1"
        os.execv("/usr/bin/python3", ["/usr/bin/python3", os.path.abspath(__file__)])
    raise

def hb(msg):
    print(f"[hb {time.strftime('%H:%M:%S')}] {msg}", flush=True)

def run(cmd, **kw):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, **kw)

for pat in ("llama-serve[r]", "ggml-rpc-serve[r]", "llama-benc[h]", "llama-cli", "proof120[1]"):
    run(f"pkill -f '{pat}'")

OUT = "~/discovery-9070xt"
EMU = OUT + "/emuisa1010"
os.makedirs(EMU, exist_ok=True)
PROBE = OUT + "/probe1010"
ENV = "LD_LIBRARY_PATH=~/hipblaslt-gfx1010-install/lib:~/rocblas-gfx1010-install/lib:/opt/rocm/lib "

ACT = "~/joe-link/activity.json"
TOTAL = 5
_done = [0]
def activity(working_on, state):
    try:
        with open(ACT, "w") as f:
            json.dump({"device": "5700 XT (gfx1010)", "working_on": working_on,
                       "started": time.strftime("%I:%M %p"), "state": state,
                       "progress": f"row {_done[0]} of {TOTAL}"}, f)
    except Exception as e:
        hb(f"activity write failed: {e}")

A = np.load(OUT + "/A2048.npy"); B = np.load(OUT + "/B2048.npy")
CREF = np.load(OUT + "/Cref2048.npy")
M = N = K = 2048
CREF_NORM = float(np.sqrt(np.sum(CREF ** 2)))

def probe(args):
    r = run(ENV + PROBE + " --arch gfx1010 " + args)
    tf = None
    for line in (r.stdout + r.stderr).splitlines():
        if line.startswith("RESULT"):
            for tok in line.split():
                if tok.startswith("tf="):
                    try:
                        v = float(tok[3:])
                        tf = v if v > 0 else None
                    except ValueError: pass
    return tf

A8 = EMU + "/A8i.bin"; B8 = EMU + "/B8i.bin"; C8 = EMU + "/C8i.bin"
sA = float(np.max(np.abs(A))) / 127.0; sB = float(np.max(np.abs(B))) / 127.0
np.round(A / sA).astype(np.int8).tofile(A8); np.round(B / sB).astype(np.int8).tofile(B8)

cells = []
INT8_SEM = "int8 elements, dot-product accumulation into int32 (the type's accumulation rule), executed on this device's int8 GEMM route (rocBLAS-1010 GemmEx via the hipblas frontend, int32 accumulation, per-tensor symmetric quantization; the hipblasLt igrid attempt was refused by the heuristic, tf=-1, as in job06)"
for nm, sem in (("cpu_int8_vnni_vector", "VNNI semantics: groups of 4 int8 multiply-accumulate into one int32 per group. "),
                ("amx_tile_int8", "AMX tile semantics: int8 tile outer products accumulate into int32 tiles. "),
                ("neon_int8_vector", "NEON SDOT semantics: groups of 4 int8 dot into int32 lanes. "),
                ("arm_int8_dot_vector", "ARM int8 dot-product semantics: int8 elements accumulate into int32. "),
                ("mve_int8_vector", "MVE integer-vector semantics: int8 elements accumulate into int32. ")):
    activity(f"{nm} - emulated (ISA semantics)", "running")
    if os.path.exists(C8): os.remove(C8)
    tf = probe(f"--mode hgrid --dtype int8 --a {A8} --b {B8} --c {C8} --reps 10")
    err = None
    if tf is not None and os.path.exists(C8):
        Ci = np.fromfile(C8, dtype=np.int32).reshape(N, M).T.astype(np.float64) * (sA * sB)
        err = float(np.sqrt(np.sum((Ci - CREF) ** 2)) / CREF_NORM)
    _done[0] += 1
    cells.append({"type": nm, "route": "emulated int8-dot semantics -> rocBLAS-1010 GemmEx int8 (int32 accumulation)",
                  "tf": tf, "err": err, "note": sem + INT8_SEM})
    hb(f"CELL {nm} tf={tf} err={err}")
    activity(f"{nm} - emulated (ISA semantics)", "running")

json.dump(cells, open(OUT + "/cells_job12b.json", "w"), indent=1)
activity("5700 XT int8-dot ISA rows complete", "done")
hb(f"cells_job12b.json written ({len(cells)} cells); JOB12B DONE")
