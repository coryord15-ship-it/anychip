#!/usr/bin/env python3
"""Discovery grid - job 8: RX 5700 XT (gfx1010) FP8 pair, emulated.
job06's native hipblasLt attempt for fp8_e4m3/fp8_e5m2 was refused by
the heuristic (cnt=0 - no FP8 path exists for gfx1010 in the stack).
This job measures both types the emulated way: operands quantized to
the FP8 grid WITH per-tensor scales (the type's real usage, matching
how the 9070's native cells were run), dequantized, GEMM via the
rocBLAS-1010 fp16 carrier, graded vs the FP64 anchor.
First job under the activity-progress contract extension (Dec 12,
6:43 PM): activity.json carries a "progress" field updated per type."""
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
EMU = OUT + "/emu1010"
os.makedirs(EMU, exist_ok=True)
sys.path.insert(0, OUT + "/kit")
os.chdir(OUT + "/kit")
import format_simulator as fs

ACT = "~/joe-link/activity.json"
def activity(working_on, state, progress=None):
    d = {"device": "5700 XT (gfx1010)", "working_on": working_on,
         "started": time.strftime("%I:%M %p"), "state": state}
    if progress is not None:
        d["progress"] = progress
    try:
        with open(ACT, "w") as f:
            json.dump(d, f)
    except Exception as e:
        hb(f"activity write failed: {e}")

A = np.load(OUT + "/A2048.npy"); B = np.load(OUT + "/B2048.npy")
CREF = np.load(OUT + "/Cref2048.npy")
M = N = K = 2048
CREF_NORM = float(np.sqrt(np.sum(CREF ** 2)))
PROBE = OUT + "/probe1010"
ENV = "LD_LIBRARY_PATH=~/hipblaslt-gfx1010-install/lib:~/rocblas-gfx1010-install/lib:/opt/rocm/lib "
if not os.path.exists(PROBE):
    hb("probe1010 MISSING - stopping"); activity("fp8 pair - probe missing", "done"); sys.exit(1)

def probe(args):
    r = run(ENV + PROBE + " --arch gfx1010 " + args)
    tf = None
    for line in (r.stdout + r.stderr).splitlines():
        if line.startswith("RESULT"):
            for tok in line.split():
                if tok.startswith("tf="):
                    try: tf = float(tok[3:])
                    except ValueError: pass
    return tf

def read_c(path, dtype):
    return np.fromfile(path, dtype=dtype).reshape(N, M).T.astype(np.float64)

cells = []
TYPES = [("fp8_e4m3", 4, 3, {"overflow": "clamp", "top_field": "fn"}),
         ("fp8_e5m2", 5, 2, {})]
for i, (name, e, m, sem) in enumerate(TYPES, 1):
    activity(f"{name} - emulated route (per-tensor scaled)", "running",
             progress=f"type {i} of {len(TYPES)}")
    layout = {"name": name, "exponent": e, "mantissa": m}
    layout.update(sem)
    maxfin = fs.max_finite(layout)
    def q_scaled(x):
        s = float(np.max(np.abs(x))) / maxfin
        return fs._quantize_array(x / s, layout) * s, s
    Aq, sA = q_scaled(A); Bq, sB = q_scaled(B)
    oq = float(np.sqrt(np.mean((Aq - A) ** 2)) / np.sqrt(np.mean(A ** 2)))
    pa = f"{EMU}/A8.bin"; pb = f"{EMU}/B8.bin"; pc = f"{EMU}/C8.bin"
    Aq.astype(np.float16).tofile(pa); Bq.astype(np.float16).tofile(pb)
    if os.path.exists(pc): os.remove(pc)
    tf = probe(f"--mode hgrid --dtype fp16 --a {pa} --b {pb} --c {pc} --reps 10")
    err = None
    if os.path.exists(pc):
        C = read_c(pc, np.float32)
        err = float(np.sqrt(np.sum((C - CREF) ** 2)) / CREF_NORM)
    cells.append({"type": name, "route": "emulated dequant->fp16 GEMM (per-tensor scaled quantization)",
                  "tf": tf, "err": err, "operand_rel_rms": oq})
    hb(f"CELL {name} [emulated->fp16, scaled] tf={tf} err={err} opq={oq:.3e}")

json.dump(cells, open(OUT + "/cells_job08.json", "w"), indent=1)
activity("5700 XT FP8 pair complete", "done", progress=f"type {len(TYPES)} of {len(TYPES)}")
hb(f"cells_job08.json written ({len(cells)} cells); JOB8 DONE")
