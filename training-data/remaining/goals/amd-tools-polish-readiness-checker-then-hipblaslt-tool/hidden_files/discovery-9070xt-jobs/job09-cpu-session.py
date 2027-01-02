#!/usr/bin/env python3
"""Discovery grid - job 9: Ryzen 9 9900X3D CPU session.
The CPU is a first-class device in the grid (and it is also the grading
anchor - its FP64 GEMM is Cref itself; the fp64 cell verifies the
anchor route reproduces Cref exactly). Routes available in the box's
installed stack (recon job 20261212-184548): numpy 1.26.4/OpenBLAS for
fp64/fp32/complex natives, numpy fp16 storage route (fp32 compute) as
the fp16 shim, kit-semantics emulation with numpy carriers for the
rest. torch/oneDNN are NOT installed, so the x86 ISA rows (AVX512-FP16
/ BF16-dot / VNNI) have silicon present (cpuinfo flags) but no library
route - they are recorded absent-with-reason by the coordinator, not
here. AMX/ARM rows likewise. Saves cells_job09.json.
Activity progress: "cell i of N" at every cell boundary."""
import json, os, subprocess, sys, time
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

def run(cmd, **kw):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, **kw)

OUT = "~/discovery-9070xt"
EMU = OUT + "/emucpu"
os.makedirs(EMU, exist_ok=True)
sys.path.insert(0, OUT + "/kit")
os.chdir(OUT + "/kit")
import format_simulator as fs
import type_sweep as ts

ACT = "~/joe-link/activity.json"
TOTAL = 43  # 35 measured registry cells + 8 candidate cells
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
hb(f"numpy {np.__version__}, cpus={os.cpu_count()}, OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}")

def gemm_timed(Ac, Bc, reps):
    """Time Ac@Bc (numpy), return (C float64, TFLOPS with 2MNK convention)."""
    Ac @ Bc  # warmup
    t0 = time.perf_counter()
    for _ in range(reps):
        C = Ac @ Bc
    dt = (time.perf_counter() - t0) / reps
    return C.astype(np.float64), 2.0 * M * N * K / dt / 1e12

cells = []
def record(name, route, tf, err, note, opq=None):
    _done[0] += 1
    activity(f"{name} - {route}", "running")
    cells.append({"type": name, "route": route, "tf": tf, "err": err,
                  "operand_rel_rms": opq, "note": note})
    hb(f"CELL {name} [{route}] tf={tf} err={err}" + (f" opq={opq:.3e}" if opq is not None else "") + f" :: {note}")

def err_of(C):
    return float(np.sqrt(np.sum((C - CREF) ** 2)) / CREF_NORM)

# ---------- natives ----------
C, tf = gemm_timed(A, B, 5)
record("fp64", "native numpy/OpenBLAS dgemm", tf, err_of(C),
       "the anchor route itself: numpy float64 matmul (OpenBLAS) - error vs Cref is the route reproducing its own anchor")
C, tf = gemm_timed(A.astype(np.float32), B.astype(np.float32), 10)
record("fp32", "native numpy/OpenBLAS sgemm", tf, err_of(C), "numpy float32 matmul (OpenBLAS), all threads")
A16 = A.astype(np.float16); B16 = B.astype(np.float16)
C, tf = gemm_timed(A16, B16, 5)
record("fp16", "shimmed numpy float16 storage (fp32 compute)", tf, err_of(C),
       "numpy float16 matmul upconverts to fp32 compute - a conversion shim, honestly labeled; no AVX512-FP16 library route is installed")
A_c = (A + 1j * B).astype(np.complex128); B_c = (B + 1j * A).astype(np.complex128)
CREF_C = A_c @ B_c
CNORM = float(np.sqrt(np.sum(np.abs(CREF_C) ** 2)))
def cerr(C):
    return float(np.sqrt(np.sum(np.abs(C - CREF_C) ** 2)) / CNORM)
C, _ = gemm_timed(A_c, B_c, 5)
# complex flops counted 4x real (8MNK) - same convention as the GPU complex cells
Ac64 = A_c; Bc64 = B_c
Ac64 @ Bc64
t0 = time.perf_counter()
for _ in range(5): C = Ac64 @ Bc64
tfz = 8.0 * M * N * K / ((time.perf_counter() - t0) / 5) / 1e12
record("complex_fp64", "native numpy/OpenBLAS zgemm", tfz, cerr(C), "complex flops counted 4x real (8MNK), same convention as GPU cells")
A_c32 = A_c.astype(np.complex64); B_c32 = B_c.astype(np.complex64)
A_c32 @ B_c32
t0 = time.perf_counter()
for _ in range(10): C = A_c32 @ B_c32
tfc = 8.0 * M * N * K / ((time.perf_counter() - t0) / 10) / 1e12
record("complex_fp32", "native numpy/OpenBLAS cgemm", tfc, cerr(C), "complex flops counted 4x real (8MNK)")

# ---------- emulated ----------
def emu_cell(name, Aq, Bq, note):
    Aq = np.asarray(Aq, dtype=np.float64).reshape(A.shape)
    Bq = np.asarray(Bq, dtype=np.float64).reshape(B.shape)
    oq = float(np.sqrt(np.mean((Aq - A) ** 2)) / np.sqrt(np.mean(A ** 2)))
    if oq < 1e-6:
        C, tf = gemm_timed(Aq, Bq, 5); carrier = "fp64"
    else:
        C, tf = gemm_timed(Aq.astype(np.float32), Bq.astype(np.float32), 10); carrier = "fp32"
    record(name, f"emulated dequant->{carrier} GEMM (numpy/OpenBLAS)", tf, err_of(C), note, opq=oq)

def q_float(x, layout):
    return fs._quantize_array(x, layout)
def q_spec(x, spec):
    return np.asarray(fs.quantize_spec(list(x), spec), dtype=np.float64)

for nm in ("fp4_e2m1", "fp6_e3m2", "fp6_e2m3", "fp8_e4m3_fnuz", "fp8_e5m2_fnuz", "fp16_arm_alt"):
    try:
        layout = fs.candidate_from_registry(nm)
        emu_cell(nm, q_float(Af, layout).reshape(A.shape), q_float(Bf, layout).reshape(B.shape),
                 "kit registry layout, vectorized quantizer")
    except Exception as e:
        hb(f"CELL {nm} FAILED: {type(e).__name__}: {e}")
        cells.append({"type": nm, "route": "emulated", "tf": None, "err": None, "note": f"FAILED {e}"})
        _done[0] += 1

# plain fp8 with per-tensor scales (the type's real usage, as job08)
for nm, e, m, sem in (("fp8_e4m3", 4, 3, {"overflow": "clamp", "top_field": "fn"}), ("fp8_e5m2", 5, 2, {})):
    layout = {"name": nm, "exponent": e, "mantissa": m}; layout.update(sem)
    maxfin = fs.max_finite(layout)
    def qs(x, layout=layout, maxfin=maxfin):
        s = float(np.max(np.abs(x))) / maxfin
        return fs._quantize_array(x / s, layout) * s
    emu_cell(nm, qs(A), qs(B), "per-tensor scaled FP8 grid (the type's real usage), kit quantizer")

# bf16: round-to-nearest-even to the bf16 grid, fp32 carrier
def to_bf16_vals(x):
    u = x.astype(np.float32).view(np.uint32)
    lsb = (u >> 16) & 1
    codes = ((u + 0x7FFF + lsb) >> 16).astype(np.uint32)
    return (codes << 16).view(np.float32).astype(np.float64)
emu_cell("bf16", to_bf16_vals(Af).reshape(A.shape), to_bf16_vals(Bf).reshape(B.shape),
         "operands rounded to the bf16 grid (RNE), fp32 carrier - no AVX512-BF16 library route installed (torch absent), so the CPU's bf16 cell is emulated here")

emu_cell("tf32", q_float(Af, {"name": "tf32", "exponent": 8, "mantissa": 10}).reshape(A.shape),
         q_float(Bf, {"name": "tf32", "exponent": 8, "mantissa": 10}).reshape(B.shape),
         "mantissa-rounded operands + fp32 carrier (no TF32 hardware concept on this CPU; the grid cell is the format's error/speed via emulation)")
emu_cell("fp80_x87", Af.astype(np.longdouble).astype(np.float64).reshape(A.shape),
         Bf.astype(np.longdouble).astype(np.float64).reshape(B.shape),
         "operands rounded through x87 80-bit longdouble (native to this CPU's FPU); carrier GEMM")
emu_cell("fp128", Af.reshape(A.shape), Bf.reshape(B.shape),
         "fp128-grid quantization is identity on float64 data; fp64 carrier GEMM")

for nm, digits, emax in (("decimal32", 7, 96), ("decimal64", 16, 384), ("decimal128", 34, 6144)):
    ctx = Context(prec=digits, Emax=emax, Emin=-emax)
    def dq(x, ctx=ctx):
        return np.array([float(ctx.plus(Decimal(float(v)))) for v in x], dtype=np.float64)
    t0 = time.time()
    Aq = dq(Af).reshape(A.shape); Bq = dq(Bf).reshape(B.shape)
    hb(f"{nm} decimal quantization took {time.time()-t0:.0f}s")
    emu_cell(nm, Aq, Bq, f"decimal module, {digits} significant digits")

for nm, bits, signed in (("int4", 4, True), ("int8", 8, True), ("uint8", 8, False), ("int16", 16, True),
                         ("uint16", 16, False), ("int32", 32, True), ("uint32", 32, False),
                         ("int64", 64, True), ("uint64", 64, False)):
    spec = {"kind": "int", "name": nm, "bits": bits, "signed": signed}
    emu_cell(nm, q_spec(Af, spec).reshape(A.shape), q_spec(Bf, spec).reshape(B.shape),
             "kit per-tensor symmetric int quantization semantics" +
             ("; no VNNI library route installed (torch absent) - the int8 cell is emulated via the fp32 carrier" if nm == "int8" else ""))

inc_names, inc_specs = ts.brief_incumbents()
spec_by_name = {s["name"]: s for s in inc_specs}
emu_cell("mxfp4", q_spec(Af, spec_by_name["mxfp4"]).reshape(A.shape),
         q_spec(Bf, spec_by_name["mxfp4"]).reshape(B.shape), "kit MXFP4 spec (e2m1 elem, b32, E8M0 scale)")
emu_cell("mxint8", q_spec(Af, spec_by_name["mxint8"]).reshape(A.shape),
         q_spec(Bf, spec_by_name["mxint8"]).reshape(B.shape), "kit MXINT8 spec (int8 elem, b32, E8M0 scale)")
mxfp8 = {"kind": "block", "name": "mxfp8", "element": {"name": "f8_e4m3", "exponent": 4, "mantissa": 3},
         "block_size": 32, "scale": "e8m0"}
emu_cell("mxfp8", q_spec(Af, mxfp8).reshape(A.shape), q_spec(Bf, mxfp8).reshape(B.shape),
         "e4m3 element variant, b32, E8M0 scale")
mxfp6 = {"kind": "block", "name": "mxfp6", "element": {"name": "f6_e3m2", "exponent": 3, "mantissa": 2},
         "block_size": 32, "scale": "e8m0"}
emu_cell("mxfp6", q_spec(Af, mxfp6).reshape(A.shape), q_spec(Bf, mxfp6).reshape(B.shape),
         "e3m2 element variant, b32, E8M0 scale")
nvfp4 = {"kind": "block", "name": "nvfp4", "element": {"name": "f4_e2m1", "exponent": 2, "mantissa": 1},
         "block_size": 16, "scale": "fp8_e4m3"}
emu_cell("nvfp4", q_spec(Af, nvfp4).reshape(A.shape), q_spec(Bf, nvfp4).reshape(B.shape),
         "kit block spec with FP8 E4M3 block scales; NVFP4's per-tensor FP32 scale not expressible in the kit - error is an upper bound")

# complex_fp16: components rounded to fp16, cgemm carrier
A_c16 = (A.astype(np.float16).astype(np.float64) + 1j * B.astype(np.float16).astype(np.float64)).astype(np.complex64)
B_c16 = (B.astype(np.float16).astype(np.float64) + 1j * A.astype(np.float16).astype(np.float64)).astype(np.complex64)
A_c16 @ B_c16
t0 = time.perf_counter()
for _ in range(10): C = A_c16 @ B_c16
tfc16 = 8.0 * M * N * K / ((time.perf_counter() - t0) / 10) / 1e12
record("complex_fp16", "emulated via fp16 components + cgemm (numpy)", tfc16, cerr(C),
       "components rounded to fp16, complex GEMM in fp32 carrier (numpy cgemm)")

# ---------- candidates (report-only, not registry cells) ----------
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
    emu_cell(nm, q_spec(Af, spec).reshape(A.shape), q_spec(Bf, spec).reshape(B.shape),
             "discovery candidate - hardware run (CPU)")
emu_cell("house_F4-X1_f4_e1m2", q_float(Af, {"name": "f4_e1m2", "exponent": 1, "mantissa": 2}).reshape(A.shape),
         q_float(Bf, {"name": "f4_e1m2", "exponent": 1, "mantissa": 2}).reshape(B.shape),
         "house F4-X1 plain float - hardware run (CPU)")
emu_cell("cand_f16_e4m11", q_float(Af, {"name": "f16_e4m11", "exponent": 4, "mantissa": 11}).reshape(A.shape),
         q_float(Bf, {"name": "f16_e4m11", "exponent": 4, "mantissa": 11}).reshape(B.shape),
         "16-bit candidate that beat fp16 in the sweep (CPU)")

json.dump(cells, open(OUT + "/cells_job09.json", "w"), indent=1)
activity("CPU session complete", "done")
hb(f"cells_job09.json written ({len(cells)} cells); JOB9 DONE")
