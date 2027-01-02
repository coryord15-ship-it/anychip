#!/usr/bin/env python3
"""Discovery grid - job 9d: 9900X3D CPU session, part 1 (natives +
float-family emulation). job09 died silently inside its fp16 block
(agent-side limit suspected; timeout probe job09c arbitrates) - this
session is therefore split into short jobs, each well under any
plausible budget. GEMM engine: mini-benchmark picks the faster of
numpy/OpenBLAS vs system BLIS (libblis.so.4, BLAS ABI via ctypes,
BLIS_NUM_THREADS=24); the winner is named in every evidence string.
fp16 native route measured with a single timed matmul (numpy float16
matmul is ~21 s at 2048^3 - diag job09b). Saves cells_job09d.json."""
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

ACT = "~/joe-link/activity.json"
TOTAL = 20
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

# ---------- natives ----------
hb("native fp64..."); activity("fp64 - native", "running")
C, tf = gemm(np.ascontiguousarray(A), np.ascontiguousarray(B), 5)
record("fp64", f"native {ENGINE_NAME} dgemm", tf, err_of(C),
       "the anchor route class itself; error vs Cref ~0 (Cref was computed with numpy dgemm - same values, engine noted)")
hb("native fp32..."); activity("fp32 - native", "running")
C, tf = gemm(A32, B32, 10)
record("fp32", f"native {ENGINE_NAME} sgemm", tf, err_of(C), f"all-thread {ENGINE_NAME} sgemm at 2048^3")
hb("native fp16 (single timed matmul, ~21 s)..."); activity("fp16 - numpy float16 route", "running")
A16 = A.astype(np.float16); B16 = B.astype(np.float16)
t0 = time.perf_counter(); C16 = A16 @ B16; dt16 = time.perf_counter() - t0
record("fp16", "shimmed numpy float16 storage (fp32 compute)", 2.0 * M * N * K / dt16 / 1e12,
       err_of(C16.astype(np.float64)),
       "numpy float16 matmul upconverts to fp32 compute (diag job09b: 20.7 s/matmul, 0.0008 TF) - a conversion shim; no AVX512-FP16 library route is installed")
# complex natives (flops counted 4x real, GPU-cell convention)
hb("native complex..."); activity("complex natives", "running")
A_c = np.ascontiguousarray((A + 1j * B).astype(np.complex128)); B_c = np.ascontiguousarray((B + 1j * A).astype(np.complex128))
CREF_C = (A + 1j * B) @ (B + 1j * A)
CNORM = float(np.sqrt(np.sum(np.abs(CREF_C) ** 2)))
def cerr(C):
    return float(np.sqrt(np.sum(np.abs(C - CREF_C) ** 2)) / CNORM)
C, tf2 = gemm(A_c, B_c, 5)
record("complex_fp64", f"native {ENGINE_NAME} zgemm", tf2 * 4, cerr(C), "complex flops counted 4x real (8MNK), same convention as GPU cells")
A_c32 = np.ascontiguousarray(A_c, dtype=np.complex64); B_c32 = np.ascontiguousarray(B_c, dtype=np.complex64)
C, tf2 = gemm(A_c32, B_c32, 10)
record("complex_fp32", f"native {ENGINE_NAME} cgemm", tf2 * 4, cerr(C), "complex flops counted 4x real (8MNK)")

# ---------- emulated: float family ----------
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

def q_float(x, layout):
    return fs._quantize_array(x, layout)

for nm in ("fp4_e2m1", "fp6_e3m2", "fp6_e2m3", "fp8_e4m3_fnuz", "fp8_e5m2_fnuz", "fp16_arm_alt"):
    layout = fs.candidate_from_registry(nm)
    emu_cell(nm, q_float(Af, layout).reshape(A.shape), q_float(Bf, layout).reshape(B.shape),
             "kit registry layout, vectorized quantizer")
for nm, e, m, sem in (("fp8_e4m3", 4, 3, {"overflow": "clamp", "top_field": "fn"}), ("fp8_e5m2", 5, 2, {})):
    layout = {"name": nm, "exponent": e, "mantissa": m}; layout.update(sem)
    maxfin = fs.max_finite(layout)
    def qs(x, layout=layout, maxfin=maxfin):
        s = float(np.max(np.abs(x))) / maxfin
        return fs._quantize_array(x / s, layout) * s
    emu_cell(nm, qs(A), qs(B), "per-tensor scaled FP8 grid (the type's real usage), kit quantizer")
def to_bf16_vals(x):
    u = x.astype(np.float32).view(np.uint32)
    lsb = (u >> 16) & 1
    codes = ((u + 0x7FFF + lsb) >> 16).astype(np.uint32)
    return (codes << 16).view(np.float32).astype(np.float64)
emu_cell("bf16", to_bf16_vals(Af).reshape(A.shape), to_bf16_vals(Bf).reshape(B.shape),
         "operands rounded to the bf16 grid (RNE), fp32 carrier - avx512_bf16 is present in silicon (recon job09a) but no library route is installed (torch absent), so the CPU bf16 cell is emulated here")
emu_cell("tf32", q_float(Af, {"name": "tf32", "exponent": 8, "mantissa": 10}).reshape(A.shape),
         q_float(Bf, {"name": "tf32", "exponent": 8, "mantissa": 10}).reshape(B.shape),
         "mantissa-rounded operands + fp32 carrier")
emu_cell("fp80_x87", Af.astype(np.longdouble).astype(np.float64).reshape(A.shape),
         Bf.astype(np.longdouble).astype(np.float64).reshape(B.shape),
         "operands rounded through x87 80-bit longdouble (native to this CPU's FPU); carrier GEMM")
emu_cell("fp128", Af.reshape(A.shape), Bf.reshape(B.shape),
         "fp128-grid quantization is identity on float64 data; fp64 carrier GEMM")
for nm, digits, emax in (("decimal32", 7, 96), ("decimal64", 16, 384), ("decimal128", 34, 6144)):
    ctx = Context(prec=digits, Emax=emax, Emin=-emax)
    def dq(x, ctx=ctx):
        return np.array([float(ctx.plus(Decimal(float(v)))) for v in x], dtype=np.float64)
    emu_cell(nm, dq(Af).reshape(A.shape), dq(Bf).reshape(B.shape), f"decimal module, {digits} significant digits")
# complex_fp16 via fp16 components + cgemm carrier
hb("emu complex_fp16..."); activity("complex_fp16 - emulated", "running")
A_q16 = np.ascontiguousarray((A.astype(np.float16).astype(np.float64) + 1j * B.astype(np.float16).astype(np.float64)).astype(np.complex64))
B_q16 = np.ascontiguousarray((B.astype(np.float16).astype(np.float64) + 1j * A.astype(np.float16).astype(np.float64)).astype(np.complex64))
C, tf2 = gemm(A_q16, B_q16, 10)
record("complex_fp16", f"emulated via fp16 components + cgemm ({ENGINE_NAME})", tf2 * 4, cerr(C),
       "components rounded to fp16, complex GEMM in fp32 carrier")

json.dump(cells, open(OUT + "/cells_job09d.json", "w"), indent=1)
activity("CPU session part 1 complete", "done")
hb(f"cells_job09d.json written ({len(cells)} cells); JOB9D DONE")
