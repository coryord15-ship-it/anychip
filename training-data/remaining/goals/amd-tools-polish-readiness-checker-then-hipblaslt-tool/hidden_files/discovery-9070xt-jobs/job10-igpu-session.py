#!/usr/bin/env python3
"""Discovery grid - job 10 (v2): Radeon iGPU (gfx1036) session.
Route per the banked record: from-source rocBLAS gfx1036
(~/rocblas-gfx1036-install) under HSA_OVERRIDE_GFX_VERSION=10.3.0
(probe process only; NEVER applied to gfx1010 work). Grid GEMMs at
2048^3 are small - the historical iGPU freezes were 35B model loads.
v2 fixes the mode names: probe1036 is compiled from gemm_probe.cpp,
whose real modes are grid/dgemm/tf32/cgemm/zgemm (v1's hgrid/igrid/
cgrid/zgrid would have fallen into the synthetic scan branch - the
job11 lesson). Covers: natives preamble, the full emulated set, the
17 ISA semantic-emulation rows, and the 8 candidate runs.
Saves cells_job10.json."""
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

for pat in ("llama-serve[r]", "ggml-rpc-serve[r]", "llama-benc[h]", "llama-cli", "proof120[1]"):
    run(f"pkill -f '{pat}'")

OUT = "~/discovery-9070xt"
EMU = OUT + "/emu1036"
os.makedirs(EMU, exist_ok=True)
sys.path.insert(0, OUT + "/kit")
os.chdir(OUT + "/kit")
import format_simulator as fs
import type_sweep as ts

ACT = "~/joe-link/activity.json"
TOTAL = [0]; DONE = [0]
def activity(working_on, state):
    try:
        with open(ACT, "w") as f:
            json.dump({"device": "iGPU (gfx1036)", "working_on": working_on,
                       "started": time.strftime("%I:%M %p"), "state": state,
                       "progress": f"cell {DONE[0]} of {TOTAL[0]}" if TOTAL[0] else "preamble"}, f)
    except Exception as e:
        hb(f"activity write failed: {e}")

A = np.load(OUT + "/A2048.npy"); B = np.load(OUT + "/B2048.npy")
CREF = np.load(OUT + "/Cref2048.npy")
M = N = K = 2048
CREF_NORM = float(np.sqrt(np.sum(CREF ** 2)))
Af = A.reshape(-1); Bf = B.reshape(-1)

SRC = OUT + "/gemm_probe.cpp"
PROBE = OUT + "/probe1036"
ENV = ("HIP_VISIBLE_DEVICES=2 HSA_OVERRIDE_GFX_VERSION=10.3.0 "
       "LD_LIBRARY_PATH=~/rocblas-gfx1036-install/lib:/opt/rocm/lib ")
activity("compiling probe1036", "running")
if not os.path.exists(PROBE):
    r = run(f"/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1036 -o {PROBE} {SRC} "
            "-I/opt/rocm/include -L/opt/rocm/lib -lhipblas -lhipblaslt -lrocblas -lamdhip64 2>&1 | tail -3")
    hb("compile probe1036: " + (r.stdout.strip() or "ok"))
if not os.path.exists(PROBE):
    hb("probe1036 build FAILED - stopping"); activity("probe1036 build failed", "done"); sys.exit(1)
r = run(ENV + PROBE + " --list")
for line in (r.stdout + r.stderr).splitlines():
    if line.startswith(("DEVICE", "USING")):
        hb("probe: " + line)

def probe(args):
    r = run(ENV + PROBE + " --arch gfx1030 " + args)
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

DT = {"fp16": np.float16, "fp32": np.float32, "fp64": np.float64}
def gemm(mode, dtype, Apath, Bpath, Cpath, reps=10):
    if os.path.exists(Cpath): os.remove(Cpath)
    tf = probe(f"--mode {mode} --dtype {dtype} --a {Apath} --b {Bpath} --c {Cpath} --reps {reps}")
    if tf is None or not os.path.exists(Cpath):
        return None, None
    C = np.fromfile(Cpath, dtype=DT[dtype]).reshape(N, M).T.astype(np.float64)
    return tf, float(np.sqrt(np.sum((C - CREF) ** 2)) / CREF_NORM)

A16 = EMU + "/A16.bin"; B16 = EMU + "/B16.bin"
A.astype(np.float16).tofile(A16); B.astype(np.float16).tofile(B16)
A32 = EMU + "/A32.bin"; B32 = EMU + "/B32.bin"
A.astype(np.float32).tofile(A32); B.astype(np.float32).tofile(B32)
A64 = EMU + "/A64.bin"; B64 = EMU + "/B64.bin"
A.tofile(A64); B.tofile(B64)

cells = []
def record(name, route, tf, err, note, opq=None):
    DONE[0] += 1
    cells.append({"type": name, "route": route, "tf": tf, "err": err,
                  "operand_rel_rms": opq, "note": note})
    hb(f"CELL {name} [{route}] tf={tf} err={err}" + (f" opq={opq:.3e}" if opq is not None else "") + f" :: {note}")
    activity(f"{name} - {route}", "running")

# ---- preamble: natives + carrier availability ----
activity("carrier preamble - fp16/fp32/fp64/int8/complex attempts", "running")
tf16, err16 = gemm("grid", "fp16", A16, B16, EMU + "/Cp16.bin")
hb(f"fp16 grid: tf={tf16} err={err16}")
tf32_, err32 = gemm("grid", "fp32", A32, B32, EMU + "/Cp32.bin")
hb(f"fp32 grid: tf={tf32_} err={err32}")
tfd, errd = gemm("dgemm", "fp64", A64, B64, EMU + "/Cpd.bin", reps=5)
hb(f"fp64 dgemm: tf={tfd} err={errd}")

A8 = EMU + "/A8i.bin"; B8 = EMU + "/B8i.bin"; C8 = EMU + "/C8i.bin"
sA = float(np.max(np.abs(A))) / 127.0; sB = float(np.max(np.abs(B))) / 127.0
np.round(A / sA).astype(np.int8).tofile(A8); np.round(B / sB).astype(np.int8).tofile(B8)
if os.path.exists(C8): os.remove(C8)
tfi = probe(f"--mode grid --dtype int8 --a {A8} --b {B8} --c {C8} --reps 10")
erri = None
if tfi is not None and os.path.exists(C8):
    Ci = np.fromfile(C8, dtype=np.int32).reshape(N, M).T.astype(np.float64) * (sA * sB)
    erri = float(np.sqrt(np.sum((Ci - CREF) ** 2)) / CREF_NORM)
hb(f"int8 grid: tf={tfi} err={erri}")

CPLX = EMU + "/cplx"; os.makedirs(CPLX, exist_ok=True)
np.stack([A, B], axis=-1).astype(np.float32).tofile(CPLX + "/AC32.bin")
np.stack([B, A], axis=-1).astype(np.float32).tofile(CPLX + "/BC32.bin")
np.stack([A, B], axis=-1).astype(np.float64).tofile(CPLX + "/AC64.bin")
np.stack([B, A], axis=-1).astype(np.float64).tofile(CPLX + "/BC64.bin")
CREF_CR = A @ B - B @ A; CREF_CI = A @ A + B @ B
CNORM = float(np.sqrt(np.sum(CREF_CR ** 2 + CREF_CI ** 2)))
def cerr(cpath, wide):
    raw = np.fromfile(cpath, dtype=np.float64 if wide else np.float32)
    C = raw.reshape(N, M, 2).transpose(1, 0, 2)
    return float(np.sqrt(np.sum((C[:, :, 0] - CREF_CR) ** 2 + (C[:, :, 1] - CREF_CI) ** 2)) / CNORM)
tfc_ = probe(f"--mode cgemm --a {CPLX}/AC32.bin --b {CPLX}/BC32.bin --c {CPLX}/CC32.bin --reps 10")
errc = cerr(CPLX + "/CC32.bin", False) if tfc_ is not None and os.path.exists(CPLX + "/CC32.bin") else None
hb(f"complex_fp32 cgemm: tf={tfc_} err={errc}")
tfz_ = probe(f"--mode zgemm --a {CPLX}/AC64.bin --b {CPLX}/BC64.bin --c {CPLX}/CC64.bin --reps 5")
errz = cerr(CPLX + "/CC64.bin", True) if tfz_ is not None and os.path.exists(CPLX + "/CC64.bin") else None
hb(f"complex_fp64 zgemm: tf={tfz_} err={errz}")

CAR16 = tf16 is not None and err16 is not None and err16 < 2e-3
CAR32 = tf32_ is not None and err32 is not None and err32 < 1e-5
CARD = tfd is not None and errd is not None and errd < 1e-12
hb(f"carriers usable: fp16={CAR16} fp32={CAR32} fp64={CARD}")
TOTAL[0] = 7 + 28 + 17 + 8

if tf32_ is not None:
    record("fp32", "shimmed rocBLAS-1036 (HSA override 10.3.0, hipblasLt grid)", tf32_, err32,
           "grid-protocol measurement under HSA_OVERRIDE_GFX_VERSION=10.3.0 with the from-source rocBLAS gfx1036; the override is the shim (supersedes the torch-era 0.5 TF backfill cell)")
if tf16 is not None:
    record("fp16", "attempted rocBLAS-1036 grid fp16 (HSA override 10.3.0)", tf16, err16,
           "in-session rocBLAS attempt; coordinator judges sanity vs the backfilled absent verdict (torch gate WRONG, maxerr 84.5625)")
if tfd is not None:
    record("fp64", "native rocBLAS-1036 dgemm (HSA override 10.3.0)", tfd, errd, "direct dgemm measurement on gfx1036")
if tfi is not None:
    record("int8", "rocBLAS-1036 grid int8 (hipblasLt, int32 accumulation, HSA override)", tfi, erri,
           "per-tensor symmetric int8, scales folded back in-job")
if tfc_ is not None:
    record("complex_fp32", "native rocBLAS-1036 cgemm (HSA override 10.3.0)", tfc_, errc, "complex flops counted 4x real (probe convention)")
if tfz_ is not None:
    record("complex_fp64", "native rocBLAS-1036 zgemm (HSA override 10.3.0)", tfz_, errz, "complex flops counted 4x real (probe convention)")

# ---- emulated set ----
def write_ops(Aq, Bq, carrier):
    pa = f"{EMU}/Aq.bin"; pb = f"{EMU}/Bq.bin"
    Aq.astype(DT[carrier]).tofile(pa); Bq.astype(DT[carrier]).tofile(pb)
    return pa, pb
def emu_cell(name, Aq, Bq, note):
    Aq = np.asarray(Aq, dtype=np.float64).reshape(A.shape)
    Bq = np.asarray(Bq, dtype=np.float64).reshape(B.shape)
    oq = float(np.sqrt(np.mean((Aq - A) ** 2)) / np.sqrt(np.mean(A ** 2)))
    hb(f"emu {name} (opq={oq:.3e})...")
    if oq < 1e-6 and CARD:
        carrier = "fp64"; mode = "dgemm"
    elif oq < 5e-4 or not CAR16:
        carrier = "fp32"; mode = "grid"
    else:
        carrier = "fp16"; mode = "grid"
    pa, pb = write_ops(Aq, Bq, carrier)
    tf, err = gemm(mode, carrier, pa, pb, EMU + "/Cq.bin", reps=5 if carrier == "fp64" else 10)
    record(name, f"emulated dequant->{carrier} GEMM (rocBLAS-1036, HSA override)", tf, err, note, opq=oq)

if CAR32:
    def q_float(x, layout): return fs._quantize_array(x, layout)
    def q_spec(x, spec): return np.asarray(fs.quantize_spec(list(x), spec), dtype=np.float64)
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
    emu_cell("tf32", q_float(Af, {"name": "tf32", "exponent": 8, "mantissa": 10}).reshape(A.shape),
             q_float(Bf, {"name": "tf32", "exponent": 8, "mantissa": 10}).reshape(B.shape),
             "mantissa-rounded operands + FP32 carrier (no TF32 path on gfx1036)")
    emu_cell("fp80_x87", Af.astype(np.longdouble).astype(np.float64).reshape(A.shape),
             Bf.astype(np.longdouble).astype(np.float64).reshape(B.shape), "operands rounded through x87 80-bit longdouble")
    emu_cell("fp128", Af.reshape(A.shape), Bf.reshape(B.shape), "fp128-grid quantization is identity on float64 data; widest available carrier GEMM")
    for nm, digits, emax in (("decimal32", 7, 96), ("decimal64", 16, 384), ("decimal128", 34, 6144)):
        ctx = Context(prec=digits, Emax=emax, Emin=-emax)
        def dq(x, ctx=ctx):
            return np.array([float(ctx.plus(Decimal(float(v)))) for v in x], dtype=np.float64)
        emu_cell(nm, dq(Af).reshape(A.shape), dq(Bf).reshape(B.shape), f"decimal module, {digits} significant digits")
    for nm, bits, signed in (("int4", 4, True), ("uint8", 8, False), ("int16", 16, True),
                             ("uint16", 16, False), ("int32", 32, True), ("uint32", 32, False),
                             ("int64", 64, True), ("uint64", 64, False)):
        spec = {"kind": "int", "name": nm, "bits": bits, "signed": signed}
        emu_cell(nm, q_spec(Af, spec).reshape(A.shape), q_spec(Bf, spec).reshape(B.shape),
                 "kit per-tensor symmetric int quantization semantics")
    inc_names, inc_specs = ts.brief_incumbents()
    spec_by_name = {s["name"]: s for s in inc_specs}
    emu_cell("mxfp4", q_spec(Af, spec_by_name["mxfp4"]).reshape(A.shape),
             q_spec(Bf, spec_by_name["mxfp4"]).reshape(B.shape), "kit MXFP4 spec (e2m1 elem, b32, E8M0 scale)")
    emu_cell("mxint8", q_spec(Af, spec_by_name["mxint8"]).reshape(A.shape),
             q_spec(Bf, spec_by_name["mxint8"]).reshape(B.shape), "kit MXINT8 spec (int8 elem, b32, E8M0 scale)")
    mxfp8 = {"kind": "block", "name": "mxfp8", "element": {"name": "f8_e4m3", "exponent": 4, "mantissa": 3},
             "block_size": 32, "scale": "e8m0"}
    emu_cell("mxfp8", q_spec(Af, mxfp8).reshape(A.shape), q_spec(Bf, mxfp8).reshape(B.shape), "e4m3 element variant, b32, E8M0 scale")
    mxfp6 = {"kind": "block", "name": "mxfp6", "element": {"name": "f6_e3m2", "exponent": 3, "mantissa": 2},
             "block_size": 32, "scale": "e8m0"}
    emu_cell("mxfp6", q_spec(Af, mxfp6).reshape(A.shape), q_spec(Bf, mxfp6).reshape(B.shape), "e3m2 element variant, b32, E8M0 scale")
    nvfp4 = {"kind": "block", "name": "nvfp4", "element": {"name": "f4_e2m1", "exponent": 2, "mantissa": 1},
             "block_size": 16, "scale": "fp8_e4m3"}
    emu_cell("nvfp4", q_spec(Af, nvfp4).reshape(A.shape), q_spec(Bf, nvfp4).reshape(B.shape),
             "kit block spec with FP8 E4M3 block scales; NVFP4's per-tensor FP32 scale not expressible in the kit - error is an upper bound")
    def to_bf16_vals(x):
        u = x.astype(np.float32).view(np.uint32)
        lsb = (u >> 16) & 1
        codes = ((u + 0x7FFF + lsb) >> 16).astype(np.uint32)
        return (codes << 16).view(np.float32).astype(np.float64)
    emu_cell("bf16", to_bf16_vals(Af).reshape(A.shape), to_bf16_vals(Bf).reshape(B.shape),
             "operands rounded to the bf16 grid (RNE), fp32 carrier - the emulated bf16 cell; native attempts documented in the profile evidence (torch gate wrong, maxerr 5.957; no bf16 dtype path in the probe stack)")

    if tfc_ is not None:
        np.stack([A.astype(np.float16).astype(np.float64), B.astype(np.float16).astype(np.float64)], axis=-1).astype(np.float32).tofile(CPLX + "/Aq16.bin")
        np.stack([B.astype(np.float16).astype(np.float64), A.astype(np.float16).astype(np.float64)], axis=-1).astype(np.float32).tofile(CPLX + "/Bq16.bin")
        tfq = probe(f"--mode cgemm --a {CPLX}/Aq16.bin --b {CPLX}/Bq16.bin --c {CPLX}/Cq16.bin --reps 10")
        errq = cerr(CPLX + "/Cq16.bin", False) if tfq is not None and os.path.exists(CPLX + "/Cq16.bin") else None
        record("complex_fp16", "emulated via fp16 components + cgemm (rocBLAS-1036)", tfq, errq,
               "components rounded to fp16, complex GEMM in fp32 carrier")

    # ---- ISA semantic-emulation rows ----
    hb("ISA rows...")
    A16q = EMU + "/A16q32.bin"; B16q = EMU + "/B16q32.bin"
    A.astype(np.float16).astype(np.float32).tofile(A16q); B.astype(np.float16).astype(np.float32).tofile(B16q)
    ABF = EMU + "/ABF32.bin"; BBF = EMU + "/BBF32.bin"
    to_bf16_vals(A).astype(np.float32).tofile(ABF); to_bf16_vals(B).astype(np.float32).tofile(BBF)
    INT8_SEM = "int8 elements, dot-product accumulation into int32 (the type's accumulation rule), executed on this device's int8 GEMM route (rocBLAS-1036 grid/int8, per-tensor symmetric quantization)"
    for nm, sem in (("cpu_int8_vnni_vector", "VNNI semantics: groups of 4 int8 multiply-accumulate into one int32 per group. "),
                    ("amx_tile_int8", "AMX tile semantics: int8 tile outer products accumulate into int32 tiles. "),
                    ("neon_int8_vector", "NEON SDOT semantics: groups of 4 int8 dot into int32 lanes. "),
                    ("arm_int8_dot_vector", "ARM int8 dot-product semantics: int8 elements accumulate into int32. "),
                    ("mve_int8_vector", "MVE integer-vector semantics: int8 elements accumulate into int32. ")):
        activity(f"{nm} - emulated (ISA semantics)", "running")
        if os.path.exists(C8): os.remove(C8)
        tfr = probe(f"--mode grid --dtype int8 --a {A8} --b {B8} --c {C8} --reps 10")
        errr = None
        if tfr is not None and os.path.exists(C8):
            Ci = np.fromfile(C8, dtype=np.int32).reshape(N, M).T.astype(np.float64) * (sA * sB)
            errr = float(np.sqrt(np.sum((Ci - CREF) ** 2)) / CREF_NORM)
        record(nm, "emulated int8-dot semantics -> int8 GEMM route (int32 accumulation)", tfr, errr, sem + INT8_SEM)
    FP32_SEM = "fp32 elements with vector FMA accumulation - the type's semantics executed on this device's fp32 GEMM carrier"
    for nm, sem in (("neon_fp32_vector", "NEON fp32 vector semantics. "),
                    ("sve_fp32_vector", "SVE fp32 vector semantics (predicated vector FMA). "),
                    ("sme_za_tile_fp32", "SME ZA tile semantics: fp32 outer-product accumulation into the ZA tile. "),
                    ("mve_fp32_vector", "MVE fp32 vector semantics. ")):
        tf, err = gemm("grid", "fp32", A32, B32, EMU + "/Ci32.bin")
        record(nm, "emulated fp32-vector semantics -> fp32 GEMM carrier", tf, err, sem + FP32_SEM)
    FP16_SEM = "fp16 elements with fp32 accumulation, executed on this device's fp32 GEMM carrier over fp16-grid operands"
    for nm, sem in (("avx512_fp16_vector", "AVX512-FP16 semantics: fp16 vector arithmetic with fp32-accumulating FMA forms. "),
                    ("neon_fp16_vector", "NEON fp16 vector semantics: fp16 elements, fp32 accumulation. "),
                    ("mve_fp16_vector", "MVE fp16 vector semantics: fp16 elements, fp32 accumulation. ")):
        tf, err = gemm("grid", "fp32", A16q, B16q, EMU + "/Ci16.bin")
        record(nm, "emulated fp16-vector semantics -> fp32 GEMM carrier (fp16-grid operands)", tf, err, sem + FP16_SEM)
    BF16_SEM = "bf16 elements with fp32 accumulation, executed on this device's fp32 GEMM carrier over bf16-grid operands"
    for nm, sem in (("cpu_bf16_dot_vector", "AVX512-BF16 dot semantics: pairs of bf16 multiply-accumulate into fp32. "),
                    ("amx_tile_bf16", "AMX tile semantics: bf16 tile outer products accumulate into fp32 tiles. "),
                    ("arm_bf16_dot_vector", "ARM bf16 dot-product semantics: bf16 elements accumulate into fp32. ")):
        tf, err = gemm("grid", "fp32", ABF, BBF, EMU + "/CiBF.bin")
        record(nm, "emulated bf16-dot semantics -> fp32 GEMM carrier (bf16-grid operands)", tf, err, sem + BF16_SEM)
    FP64_SEM = "fp64 elements with vector FMA accumulation - the type's semantics executed on this device's fp64 GEMM carrier"
    for nm, sem in (("neon_fp64_vector", "NEON fp64 vector semantics. "),
                    ("sve_fp64_vector", "SVE fp64 vector semantics. ")):
        tf, err = gemm("dgemm", "fp64", A64, B64, EMU + "/Ci64.bin", reps=5)
        record(nm, "emulated fp64-vector semantics -> fp64 GEMM carrier", tf, err, sem + FP64_SEM)

    # ---- candidates ----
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
                 "discovery candidate - hardware run (iGPU)")
    emu_cell("house_F4-X1_f4_e1m2", q_float(Af, {"name": "f4_e1m2", "exponent": 1, "mantissa": 2}).reshape(A.shape),
             q_float(Bf, {"name": "f4_e1m2", "exponent": 1, "mantissa": 2}).reshape(B.shape),
             "house F4-X1 plain float - hardware run (iGPU)")
    emu_cell("cand_f16_e4m11", q_float(Af, {"name": "f16_e4m11", "exponent": 4, "mantissa": 11}).reshape(A.shape),
             q_float(Bf, {"name": "f16_e4m11", "exponent": 4, "mantissa": 11}).reshape(B.shape),
             "16-bit candidate that beat fp16 in the sweep (iGPU)")

json.dump(cells, open(OUT + "/cells_job10.json", "w"), indent=1)
activity("iGPU session complete", "done")
hb(f"cells_job10.json written ({len(cells)} cells); JOB10 DONE")
