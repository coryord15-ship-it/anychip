#!/usr/bin/env python3
"""Discovery grid - job 9e: 9900X3D CPU session, part 2 (int family, MX/block family, candidates). job09 died silently inside its fp16 block
(agent-side limit suspected; timeout probe job09c arbitrates) - this
session is therefore split into short jobs, each well under any
plausible budget. GEMM engine: mini-benchmark picks the faster of
numpy/OpenBLAS vs system BLIS (libblis.so.4, BLAS ABI via ctypes,
BLIS_NUM_THREADS=24); the winner is named in every evidence string.
fp16 native route measured with a single timed matmul (numpy float16
matmul is ~21 s at 2048^3 - diag job09b). Saves cells_job09e.json."""
import ctypes, json, os, subprocess, sys, time
from decimal import Context, Decimal
try:
    import numpy as np
except ImportError:
    if os.environ.get("DISCOVERY_REEXEC") != "1":
        os.environ["DISCOVERY_REEXEC"] = "1"
        os.execv("/usr/bin/python3", ["/usr/bin/python3", os.path.abspath(__file__)])
    raise

def hb(msg):
    print(f"[hb {time.strftime('%H:%M:%S')}] {msg}", flush=True)

OUT = "~/discovery-9070xt"
sys.path.insert(0, OUT + "/kit")
os.chdir(OUT + "/kit")
import format_simulator as fs
import type_sweep as ts

ACT = "~/joe-link/activity.json"
TOTAL = 22
_done = [0]
def activity(working_on, state):
    try:
        with open(ACT, "w") as f:
            json.dump({"device": "9900X3D (cpu)", "working_on": working_on,
                       "started": time.strftime("%I:%M %p"), "state": state,
                       "progress": f"cell {_done[0]} of {TOTAL}"}, f)
    except Exception as e:
        hb(f"activity write failed: {e}")

A = np.load(OUT + "/A2048.npy"); B = np.load(OUT + "/B2048.npy")
CREF = np.load(OUT + "/Cref2048.npy")
M = N = K = 2048
CREF_NORM = float(np.sqrt(np.sum(CREF ** 2)))
Af = A.reshape(-1); Bf = B.reshape(-1)

# ---------- GEMM engine selection ----------
os.environ.setdefault("BLIS_NUM_THREADS", "24")
ENGINE = {"name": "numpy/OpenBLAS", "blis": None}
hb("BLIS route closed for this session: diag job09g - all three ctypes call conventions segfault (rc=-11); numpy/OpenBLAS is the session engine")

class _c64(ctypes.Structure):
    _fields_ = [("r", ctypes.c_float), ("i", ctypes.c_float)]
class _c128(ctypes.Structure):
    _fields_ = [("r", ctypes.c_double), ("i", ctypes.c_double)]

def _scalar(dtype, val):
    if dtype == np.float32: return ctypes.c_float(val)
    if dtype == np.float64: return ctypes.c_double(val)
    if dtype == np.complex64: return _c64(val, 0.0)
    return _c128(val, 0.0)

def blis_gemm(Ac, Bc):
    """Row-major C=A@B via the Fortran BLAS ABI (computes C^T=B^T A^T
    in column-major view). Supports float32/float64/complex64/complex128."""
    blis = ENGINE["blis"]
    m, k = Ac.shape; n = Bc.shape[1]
    C = np.zeros((m, n), dtype=Ac.dtype)
    dt = Ac.dtype
    fn = {"float32": "sgemm_", "float64": "dgemm_", "complex64": "cgemm_", "complex128": "zgemm_"}[str(dt)]
    f = getattr(blis, fn)
    alpha = _scalar(dt.type, 1.0); beta = _scalar(dt.type, 0.0)
    _tn = ctypes.c_char(b"N")
    f(ctypes.byref(_tn), ctypes.byref(_tn),
      ctypes.c_int(n), ctypes.c_int(m), ctypes.c_int(k),
      ctypes.byref(alpha),
      Bc.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(n),
      Ac.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(k),
      ctypes.byref(beta),
      C.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(n))
    return C

def gemm(Ac, Bc, reps):
    fn = blis_gemm if ENGINE["blis"] is not None else (lambda X, Y: X @ Y)
    fn(Ac, Bc)
    t0 = time.perf_counter()
    for _ in range(reps):
        C = fn(Ac, Bc)
    dt = (time.perf_counter() - t0) / reps
    return C, 2.0 * M * N * K / dt / 1e12

# mini-benchmark: numpy vs BLIS sgemm
A32 = np.ascontiguousarray(A, dtype=np.float32); B32 = np.ascontiguousarray(B, dtype=np.float32)
t0 = time.perf_counter(); A32 @ B32; t_np = time.perf_counter() - t0
hb(f"numpy sgemm single-run: {2.0*M*N*K/t_np/1e12:.3f} TF")
if ENGINE["blis"] is not None:
    t0 = time.perf_counter(); blis_gemm(A32, B32); t_bl = time.perf_counter() - t0
    hb(f"BLIS sgemm single-run: {2.0*M*N*K/t_bl/1e12:.3f} TF")
    if t_bl > t_np:  # BLIS slower - fall back
        ENGINE["blis"] = None; ENGINE["name"] = "numpy/OpenBLAS"
        hb("BLIS slower than numpy here - numpy engine selected")
ENGINE_NAME = ENGINE["name"]
hb(f"session GEMM engine: {ENGINE_NAME}")

cells = []
def record(name, route, tf, err, note, opq=None):
    _done[0] += 1
    cells.append({"type": name, "route": route, "tf": tf, "err": err,
                  "operand_rel_rms": opq, "note": note})
    hb(f"CELL {name} [{route}] tf={tf} err={err}" + (f" opq={opq:.3e}" if opq is not None else "") + f" :: {note}")
    activity(f"{name} - {route}", "running")

def err_of(C):
    return float(np.sqrt(np.sum((C.astype(np.float64) - CREF) ** 2)) / CREF_NORM)

cells = []
def record(name, route, tf, err, note, opq=None):
    _done[0] += 1
    cells.append({"type": name, "route": route, "tf": tf, "err": err,
                  "operand_rel_rms": opq, "note": note})
    hb(f"CELL {name} [{route}] tf={tf} err={err}" + (f" opq={opq:.3e}" if opq is not None else "") + f" :: {note}")
    activity(f"{name} - {route}", "running")

def err_of(C):
    return float(np.sqrt(np.sum((C.astype(np.float64) - CREF) ** 2)) / CREF_NORM)


# ---------- emulated: int family, MX/block family, candidates ----------
def emu_cell(name, Aq, Bq, note):
    Aq = np.ascontiguousarray(Aq, dtype=np.float64).reshape(A.shape)
    Bq = np.ascontiguousarray(Bq, dtype=np.float64).reshape(B.shape)
    oq = float(np.sqrt(np.mean((Aq - A) ** 2)) / np.sqrt(np.mean(A ** 2)))
    hb(f"emu {name} (opq={oq:.3e})..."); activity(f"{name} - emulated", "running")
    if oq < 1e-6:
        C, tf = gemm(Aq, Bq, 5); carrier = "fp64"
    else:
        C, tf = gemm(np.ascontiguousarray(Aq, dtype=np.float32), np.ascontiguousarray(Bq, dtype=np.float32), 10); carrier = "fp32"
    record(name, f"emulated dequant->{carrier} GEMM ({ENGINE_NAME})", tf, err_of(C), note, opq=oq)

def q_spec(x, spec):
    return np.asarray(fs.quantize_spec(list(x), spec), dtype=np.float64)
def q_float(x, layout):
    return fs._quantize_array(x, layout)

for nm, bits, signed in (("int4", 4, True), ("int8", 8, True), ("uint8", 8, False), ("int16", 16, True),
                         ("uint16", 16, False), ("int32", 32, True), ("uint32", 32, False),
                         ("int64", 64, True), ("uint64", 64, False)):
    hb(f"quantizing {nm}...")
    spec = {"kind": "int", "name": nm, "bits": bits, "signed": signed}
    emu_cell(nm, q_spec(Af, spec).reshape(A.shape), q_spec(Bf, spec).reshape(B.shape),
             "kit per-tensor symmetric int quantization semantics" +
             ("; avx512_vnni is present in silicon (recon job09a) but no library route is installed (torch absent) - emulated via the fp32 carrier" if nm == "int8" else ""))

inc_names, inc_specs = ts.brief_incumbents()
spec_by_name = {s["name"]: s for s in inc_specs}
hb("quantizing mxfp4...")
emu_cell("mxfp4", q_spec(Af, spec_by_name["mxfp4"]).reshape(A.shape),
         q_spec(Bf, spec_by_name["mxfp4"]).reshape(B.shape), "kit MXFP4 spec (e2m1 elem, b32, E8M0 scale)")
hb("quantizing mxint8...")
emu_cell("mxint8", q_spec(Af, spec_by_name["mxint8"]).reshape(A.shape),
         q_spec(Bf, spec_by_name["mxint8"]).reshape(B.shape), "kit MXINT8 spec (int8 elem, b32, E8M0 scale)")
mxfp8 = {"kind": "block", "name": "mxfp8", "element": {"name": "f8_e4m3", "exponent": 4, "mantissa": 3},
         "block_size": 32, "scale": "e8m0"}
hb("quantizing mxfp8...")
emu_cell("mxfp8", q_spec(Af, mxfp8).reshape(A.shape), q_spec(Bf, mxfp8).reshape(B.shape), "e4m3 element variant, b32, E8M0 scale")
mxfp6 = {"kind": "block", "name": "mxfp6", "element": {"name": "f6_e3m2", "exponent": 3, "mantissa": 2},
         "block_size": 32, "scale": "e8m0"}
hb("quantizing mxfp6...")
emu_cell("mxfp6", q_spec(Af, mxfp6).reshape(A.shape), q_spec(Bf, mxfp6).reshape(B.shape), "e3m2 element variant, b32, E8M0 scale")
nvfp4 = {"kind": "block", "name": "nvfp4", "element": {"name": "f4_e2m1", "exponent": 2, "mantissa": 1},
         "block_size": 16, "scale": "fp8_e4m3"}
hb("quantizing nvfp4...")
emu_cell("nvfp4", q_spec(Af, nvfp4).reshape(A.shape), q_spec(Bf, nvfp4).reshape(B.shape),
         "kit block spec with FP8 E4M3 block scales; NVFP4's per-tensor FP32 scale not expressible in the kit - error is an upper bound")

CANDS = {
    "cand_B8-X2_blk_int8el_b32_fp16": {"kind": "block", "name": "blk_int8el_b32_fp16",
        "element": {"kind": "int", "name": "int8el", "bits": 8, "signed": True}, "block_size": 32, "scale": "fp16"},
    "cand_B4-X1_blk_int4el_b32_fp16": {"kind": "block", "name": "blk_int4el_b32_fp16",
        "element": {"kind": "int", "name": "int4el", "bits": 4, "signed": True}, "block_size": 32, "scale": "fp16"},
    "cand_blk_int4el_b16_fp16": {"kind": "block", "name": "blk_int4el_b16_fp16",
        "element": {"kind": "int", "name": "int4el", "bits": 4, "signed": True}, "block_size": 16, "scale": "fp16"},
    "cand_blk_int8el_b16_fp16": {"kind": "block", "name": "blk_int8el_b16_fp16",
        "element": {"kind": "int", "name": "int8el", "bits": 8, "signed": True}, "block_size": 16, "scale": "fp16"},
    "house_B8-X1_blk_f8_e3m4_b32_fp16": {"kind": "block", "name": "blk_f8_e3m4_b32_fp16",
        "element": {"name": "f8_e3m4", "exponent": 3, "mantissa": 4}, "block_size": 32, "scale": "fp16"},
    "cand_blk_f8_e4m3_b32_fp16": {"kind": "block", "name": "blk_f8_e4m3_b32_fp16",
        "element": {"name": "f8_e4m3", "exponent": 4, "mantissa": 3}, "block_size": 32, "scale": "fp16"},
}
for nm, spec in CANDS.items():
    hb(f"quantizing {nm}...")
    emu_cell(nm, q_spec(Af, spec).reshape(A.shape), q_spec(Bf, spec).reshape(B.shape),
             "discovery candidate - hardware run (CPU)")
emu_cell("house_F4-X1_f4_e1m2", q_float(Af, {"name": "f4_e1m2", "exponent": 1, "mantissa": 2}).reshape(A.shape),
         q_float(Bf, {"name": "f4_e1m2", "exponent": 1, "mantissa": 2}).reshape(B.shape),
         "house F4-X1 plain float - hardware run (CPU)")
emu_cell("cand_f16_e4m11", q_float(Af, {"name": "f16_e4m11", "exponent": 4, "mantissa": 11}).reshape(A.shape),
         q_float(Bf, {"name": "f16_e4m11", "exponent": 4, "mantissa": 11}).reshape(B.shape),
         "16-bit candidate that beat fp16 in the sweep (CPU)")

json.dump(cells, open(OUT + "/cells_job09e.json", "w"), indent=1)
activity("CPU session part 2 complete", "done")
hb(f"cells_job09e.json written ({len(cells)} cells); JOB9E DONE")
