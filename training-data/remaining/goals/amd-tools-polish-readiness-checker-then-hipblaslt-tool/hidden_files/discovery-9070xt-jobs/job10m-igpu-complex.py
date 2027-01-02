#!/usr/bin/env python3
"""Discovery grid - job 10m: iGPU complex trio via real decomposition.
job10l's native torch complex matmuls on gfx1036 are WRONG (verbatim:
complex64 err 0.7837907074776698, complex128 err 0.7837907074773967 -
identical deterministic error, a broken cgemm/zgemm path in the
bundled rocBLAS 6.2 on this arch). The complex types are therefore
measured the emulated way: (A+iB)(B+iA) decomposed into four real
GEMMs on the torch carriers, graded vs the complex FP64 anchor.
Saves cells_job10m.json."""
import json, os, subprocess, sys, time
os.environ.setdefault("HIP_VISIBLE_DEVICES", "2")
os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")
try:
    import numpy as np
    import torch
except ImportError:
    if os.environ.get("DISCOVERY_REEXEC") != "1":
        os.environ["DISCOVERY_REEXEC"] = "1"
        os.execv("~/venv-torch62/bin/python",
                 ["~/venv-torch62/bin/python", os.path.abspath(__file__)])
    raise

def hb(msg):
    print(f"[hb {time.strftime('%H:%M:%S')}] {msg}", flush=True)

def run(cmd, **kw):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, **kw)

for pat in ("llama-serve[r]", "ggml-rpc-serve[r]", "llama-benc[h]", "llama-cli", "proof120[1]"):
    run(f"pkill -f '{pat}'")

OUT = "~/discovery-9070xt"
ACT = "~/joe-link/activity.json"
DONE = [0]
def activity(working_on, state):
    try:
        with open(ACT, "w") as f:
            json.dump({"device": "iGPU (gfx1036)", "working_on": working_on,
                       "started": time.strftime("%I:%M %p"), "state": state,
                       "progress": f"cell {DONE[0]} of 3"}, f)
    except Exception as e:
        hb(f"activity write failed: {e}")

DEV = "cuda"
A = np.load(OUT + "/A2048.npy"); B = np.load(OUT + "/B2048.npy")
M = N = K = 2048
CREF_CR = A @ B - B @ A; CREF_CI = A @ A + B @ B
CNORM = float(np.sqrt(np.sum(CREF_CR ** 2 + CREF_CI ** 2)))

def real_gemm(X, Y, dtype):
    tx = torch.from_numpy(np.ascontiguousarray(X, dtype=dtype)).to(DEV)
    ty = torch.from_numpy(np.ascontiguousarray(Y, dtype=dtype)).to(DEV)
    torch.cuda.synchronize()
    return tx, ty

def complex_via_real(Xr, Xi, Yr, Yi, dtype, reps=5):
    """(Xr+iXi)(Yr+iYi) via 4 real GEMMs; returns (Cr, Ci, TF with 8MNK)."""
    txr, tyr = real_gemm(Xr, Yr, dtype)
    txi, tyi = real_gemm(Xi, Yi, dtype)
    txr2, tyi2 = real_gemm(Xr, Yi, dtype)
    txi2, tyr2 = real_gemm(Xi, Yr, dtype)
    def once():
        return (txr @ tyr - txi @ tyi), (txr2 @ tyi2 + txi2 @ tyr2)
    Cr_t, Ci_t = once(); torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        Cr_t, Ci_t = once()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / reps
    return (Cr_t.cpu().numpy().astype(np.float64), Ci_t.cpu().numpy().astype(np.float64),
            8.0 * M * N * K / dt / 1e12)

def cerr(Cr, Ci):
    return float(np.sqrt(np.sum((Cr - CREF_CR) ** 2 + (Ci - CREF_CI) ** 2)) / CNORM)

cells = []
def record(name, route, tf, err, note):
    DONE[0] += 1
    cells.append({"type": name, "route": route, "tf": tf, "err": err, "note": note})
    hb(f"CELL {name} [{route}] tf={tf} err={err} :: {note}")
    activity(f"{name} - {route}", "running")

BROKEN = ("native torch complex matmul on this arch is broken (job10l verbatim: complex64 err 0.7837907074776698, "
          "complex128 err 0.7837907074773967 - identical deterministic error); measured via real decomposition instead")
activity("complex_fp32 - emulated via real decomposition", "running")
Cr, Ci, tf = complex_via_real(A, B, B, A, np.float32)
record("complex_fp32", "emulated via real/imag decomposition (4 real fp32 GEMMs, torch on gfx1036)", tf, cerr(Cr, Ci), BROKEN)
activity("complex_fp64 - emulated via real decomposition", "running")
Cr, Ci, tf = complex_via_real(A, B, B, A, np.float64)
record("complex_fp64", "emulated via real/imag decomposition (4 real fp64 GEMMs, torch on gfx1036)", tf, cerr(Cr, Ci), BROKEN)
activity("complex_fp16 - emulated via real decomposition", "running")
A16 = A.astype(np.float16).astype(np.float64); B16 = B.astype(np.float16).astype(np.float64)
Cr, Ci, tf = complex_via_real(A16, B16, B16, A16, np.float32)
record("complex_fp16", "emulated via fp16 components + real decomposition (4 real fp32 GEMMs, torch on gfx1036)", tf, cerr(Cr, Ci),
       "components rounded to fp16, complex product decomposed into real GEMMs in the fp32 carrier; " + BROKEN)

json.dump(cells, open(OUT + "/cells_job10m.json", "w"), indent=1)
activity("iGPU complex trio complete - 3 cells banked", "done")
hb(f"cells_job10m.json written ({len(cells)} cells); JOB10M DONE")
