#!/usr/bin/env python3
"""Discovery grid - job 7: RX 5700 XT (gfx1010) EMULATED session.
Mirror of job05 for gfx1010: carriers are the routes job06 verified on
this card (hipblas hgrid fp16/fp32 via rocBLAS-1010, rocBLAS dgemm,
rocBLAS cgemm). Complex natives were measured in job06 and are not
repeated; complex_fp16 rides cgemm here. Every remaining GEMM-able registry type and the
discovery candidates get a measured cell: operands quantized to the
type's grid with the kit's semantics, dequantized to a carrier dtype
(fp16 / fp32 / fp64 chosen so carrier noise stays below the type's own
quantization error), GEMM on the card, error vs the FP64 anchor.
Complex cells use rocBLAS cgemm/zgemm. Saves cells_job07.json. Maintains the activity file."""
import base64, io, json, os, subprocess, sys, time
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

def run(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True)

for pat in ("llama-serve[r]", "ggml-rpc-serve[r]", "llama-benc[h]", "llama-cli"):
    run(f"pkill -f '{pat}'")

OUT = "~/discovery-9070xt"
OPS = OUT + "/operands"
EMU = OUT + "/emu1010"
os.makedirs(EMU, exist_ok=True)
sys.path.insert(0, OUT + "/kit")
os.chdir(OUT + "/kit")
import format_simulator as fs
import type_sweep as ts


ACT = "~/joe-link/activity.json"
def activity(working_on, state):
    try:
        with open(ACT, "w") as f:
            json.dump({"device": "5700 XT (gfx1010)", "working_on": working_on,
                       "started": time.strftime("%I:%M %p"), "state": state}, f)
    except Exception as e:
        hb(f"activity write failed: {e}")

activity("5700 XT emulated session", "running")

A = np.load(OUT + "/A2048.npy"); B = np.load(OUT + "/B2048.npy")
CREF = np.load(OUT + "/Cref2048.npy")
M = N = K = 2048
CREF_NORM = float(np.sqrt(np.sum(CREF ** 2)))
Af = A.reshape(-1); Bf = B.reshape(-1)
PROBE = OUT + "/probe1010"
ENV = "LD_LIBRARY_PATH=~/hipblaslt-gfx1010-install/lib:~/rocblas-gfx1010-install/lib:/opt/rocm/lib "
if not os.path.exists(PROBE):
    hb("probe1010 MISSING (job06 must run first) - stopping")
    activity("5700 XT emulated session - probe missing", "done")
    sys.exit(1)

def probe(args):
    r = run(ENV + PROBE + " --arch gfx1010 " + args)
    tf = None
    for line in (r.stdout + r.stderr).splitlines():
        if line.startswith("RESULT"):
            for tok in line.split():
                if tok.startswith("tf="):
                    tf = float(tok[3:])
    return r.stdout + r.stderr, tf

def read_c(path, dtype):
    return np.fromfile(path, dtype=dtype).reshape(N, M).T.astype(np.float64)

cells = []
def emu_cell(name, Aq, Bq, note):
    """Quantized operands (float64 arrays) -> carrier GEMM -> cell."""
    activity(f"{name} - emulated route", "running")
    Aq = np.asarray(Aq, dtype=np.float64).reshape(A.shape)
    Bq = np.asarray(Bq, dtype=np.float64).reshape(B.shape)
    oq = float(np.sqrt(np.mean((Aq - A) ** 2)) / np.sqrt(np.mean(A ** 2)))
    carrier = "fp64" if oq < 1e-6 else ("fp32" if oq < 5e-4 else "fp16")
    if carrier == "fp64":
        pa = f"{EMU}/A.bin"; pb = f"{EMU}/B.bin"; pc = f"{EMU}/C.bin"
        Aq.astype(np.float64).tofile(pa); Bq.astype(np.float64).tofile(pb)
        _, tf = probe(f"--mode dgemm --a {pa} --b {pb} --c {pc} --reps 5")
        C = read_c(pc, np.float64) if os.path.exists(pc) else None
    elif carrier == "fp32":
        pa = f"{EMU}/A.bin"; pb = f"{EMU}/B.bin"; pc = f"{EMU}/C.bin"
        Aq.astype(np.float32).tofile(pa); Bq.astype(np.float32).tofile(pb)
        _, tf = probe(f"--mode hgrid --dtype fp32 --a {pa} --b {pb} --c {pc} --reps 10")
        C = read_c(pc, np.float32) if os.path.exists(pc) else None
    else:
        pa = f"{EMU}/A.bin"; pb = f"{EMU}/B.bin"; pc = f"{EMU}/C.bin"
        Aq.astype(np.float16).tofile(pa); Bq.astype(np.float16).tofile(pb)
        _, tf = probe(f"--mode hgrid --dtype fp16 --a {pa} --b {pb} --c {pc} --reps 10")
        C = read_c(pc, np.float32) if os.path.exists(pc) else None
    err = None
    if C is not None:
        err = float(np.sqrt(np.sum((C - CREF) ** 2)) / CREF_NORM)
    cells.append({"type": name, "route": f"emulated dequant->{carrier} GEMM",
                  "tf": tf, "err": err, "operand_rel_rms": oq, "note": note})
    hb(f"CELL {name} [emulated->{carrier}] tf={tf} err={err} opq={oq:.3e} :: {note}")

def q_float(x, layout):
    return fs._quantize_array(x, layout)

def q_spec(x, spec):
    return np.asarray(fs.quantize_spec(list(x), spec), dtype=np.float64)

# ---- plain floats via registry layouts ----
for nm in ("fp4_e2m1", "fp6_e3m2", "fp6_e2m3", "fp8_e4m3_fnuz", "fp8_e5m2_fnuz", "fp16_arm_alt"):
    try:
        layout = fs.candidate_from_registry(nm)
        emu_cell(nm, q_float(Af, layout).reshape(A.shape), q_float(Bf, layout).reshape(B.shape),
                 "kit registry layout, vectorized quantizer")
    except Exception as e:
        hb(f"CELL {nm} FAILED: {type(e).__name__}: {e}")
        cells.append({"type": nm, "route": "emulated", "tf": None, "err": None, "note": f"FAILED {e}"})

# tf32: fp32 layout with a 10-bit mantissa
tf32_layout = {"name": "tf32", "exponent": 8, "mantissa": 10}
try:
    emu_cell("tf32", q_float(Af, tf32_layout).reshape(A.shape), q_float(Bf, tf32_layout).reshape(B.shape),
             "no native TF32 path in the stack (headers lack the math mode); mantissa-rounded operands + FP32 carrier")
except Exception as e:
    hb(f"CELL tf32 FAILED: {type(e).__name__}: {e}")
    cells.append({"type": "tf32", "route": "emulated", "tf": None, "err": None, "note": f"FAILED {e}"})

# fp80_x87: numpy longdouble IS the x87 80-bit format on this CPU
emu_cell("fp80_x87", Af.astype(np.longdouble).astype(np.float64).reshape(A.shape),
         Bf.astype(np.longdouble).astype(np.float64).reshape(B.shape),
         "operands rounded through x87 80-bit longdouble; carrier GEMM")

# fp128: float64 data is exactly representable on the fp128 grid
# (53-bit significands < 112) so quantization is the identity here;
# the cell measures the FP64-carrier execution honestly labeled.
emu_cell("fp128", Af.reshape(A.shape), Bf.reshape(B.shape),
         "fp128-grid quantization is identity on float64 data; FP64 carrier GEMM; "
         "error indistinguishable from FP64 at this anchor")

# ---- decimals via the decimal module ----
for nm, digits, emax in (("decimal32", 7, 96), ("decimal64", 16, 384), ("decimal128", 34, 6144)):
    ctx = Context(prec=digits, Emax=emax, Emin=-emax)
    def dq(x, ctx=ctx):
        return np.array([float(ctx.plus(Decimal(float(v)))) for v in x], dtype=np.float64)
    t0 = time.time()
    Aq = dq(Af).reshape(A.shape); Bq = dq(Bf).reshape(B.shape)
    hb(f"{nm} decimal quantization took {time.time()-t0:.0f}s")
    emu_cell(nm, Aq, Bq, f"decimal module, {digits} significant digits")

# ---- ints via kit specs ----
for nm, bits, signed in (("int4", 4, True), ("uint8", 8, False), ("int16", 16, True),
                         ("uint16", 16, False), ("int32", 32, True), ("uint32", 32, False),
                         ("int64", 64, True), ("uint64", 64, False)):
    spec = {"kind": "int", "name": nm, "bits": bits, "signed": signed}
    emu_cell(nm, q_spec(Af, spec).reshape(A.shape), q_spec(Bf, spec).reshape(B.shape),
             "kit per-tensor symmetric int quantization semantics")

# ---- block-scaled registry types ----
inc_names, inc_specs = ts.brief_incumbents()
spec_by_name = {s["name"]: s for s in inc_specs}
emu_cell("mxfp4", q_spec(Af, spec_by_name["mxfp4"]).reshape(A.shape),
         q_spec(Bf, spec_by_name["mxfp4"]).reshape(B.shape), "kit MXFP4 spec (e2m1 elem, b32, E8M0 scale)")
emu_cell("mxint8", q_spec(Af, spec_by_name["mxint8"]).reshape(A.shape),
         q_spec(Bf, spec_by_name["mxint8"]).reshape(B.shape), "kit MXINT8 spec (int8 elem, b32, E8M0 scale)")
mxfp8 = {"kind": "block", "name": "mxfp8", "element": {"name": "f8_e4m3", "exponent": 4, "mantissa": 3},
         "block_size": 32, "scale": "e8m0"}
emu_cell("mxfp8", q_spec(Af, mxfp8).reshape(A.shape), q_spec(Bf, mxfp8).reshape(B.shape),
         "e4m3 element variant (registry allows e4m3 or e5m2), b32, E8M0 scale")
mxfp6 = {"kind": "block", "name": "mxfp6", "element": {"name": "f6_e3m2", "exponent": 3, "mantissa": 2},
         "block_size": 32, "scale": "e8m0"}
emu_cell("mxfp6", q_spec(Af, mxfp6).reshape(A.shape), q_spec(Bf, mxfp6).reshape(B.shape),
         "e3m2 element variant (registry allows e3m2 or e2m3), b32, E8M0 scale")
nvfp4 = {"kind": "block", "name": "nvfp4", "element": {"name": "f4_e2m1", "exponent": 2, "mantissa": 1},
         "block_size": 16, "scale": "fp8_e4m3"}
emu_cell("nvfp4", q_spec(Af, nvfp4).reshape(A.shape), q_spec(Bf, nvfp4).reshape(B.shape),
         "kit block spec with FP8 E4M3 block scales; NVFP4's extra per-tensor FP32 scale "
         "is not expressible in the kit — error is an upper bound")

# ---- discovery candidates + house types ----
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
             "discovery candidate — hardware run")
emu_cell("house_F4-X1_f4_e1m2", q_float(Af, {"name": "f4_e1m2", "exponent": 1, "mantissa": 2}).reshape(A.shape),
         q_float(Bf, {"name": "f4_e1m2", "exponent": 1, "mantissa": 2}).reshape(B.shape),
         "house F4-X1 plain float — hardware run (sim said degenerate)")
emu_cell("cand_f16_e4m11", q_float(Af, {"name": "f16_e4m11", "exponent": 4, "mantissa": 11}).reshape(A.shape),
         q_float(Bf, {"name": "f16_e4m11", "exponent": 4, "mantissa": 11}).reshape(B.shape),
         "16-bit candidate that beat fp16 in the sweep")

# ---- complex cells ----
A_c = (A + 1j * B).astype(np.complex128)
B_c = (B + 1j * A).astype(np.complex128)
CREF_C = A_c @ B_c
CNORM = float(np.sqrt(np.sum(np.abs(CREF_C) ** 2)))
def read_cc(path, dtype):
    raw = np.fromfile(path, dtype=dtype)
    return raw.reshape(N, M).T.astype(np.complex128)
def cell_complex(name, mode, Af_c, Bf_c, dtype, note, route):
    activity(f"{name} - {route}", "running")
    pa = f"{EMU}/Ac.bin"; pb = f"{EMU}/Bc.bin"; pc = f"{EMU}/Cc.bin"
    Af_c.astype(dtype).tofile(pa); Bf_c.astype(dtype).tofile(pb)
    _, tf = probe(f"--mode {mode} --a {pa} --b {pb} --c {pc} --reps 10")
    err = None
    if os.path.exists(pc):
        C = read_cc(pc, dtype)
        err = float(np.sqrt(np.sum(np.abs(C - CREF_C) ** 2)) / CNORM)
    cells.append({"type": name, "route": route, "tf": tf, "err": err, "note": note})
    hb(f"CELL {name} [{route}] tf={tf} err={err} :: {note}")

A_c16 = (A.astype(np.float16).astype(np.float64) + 1j * B.astype(np.float16).astype(np.float64)).astype(np.complex128)
B_c16 = (B.astype(np.float16).astype(np.float64) + 1j * A.astype(np.float16).astype(np.float64)).astype(np.complex128)
cell_complex("complex_fp16", "cgemm", A_c16, B_c16, np.complex64,
             "components rounded to fp16, complex GEMM in fp32 carrier (cgemm)",
             "emulated via fp16 components + cgemm")

json.dump(cells, open(OUT + "/cells_job07.json", "w"), indent=1)
activity("5700 XT emulated session complete", "done")
hb(f"cells_job07.json written ({len(cells)} cells); JOB7 DONE")
