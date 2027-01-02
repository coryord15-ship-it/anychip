#!/usr/bin/env python3
"""Discovery grid - job 13: cpu+igpu9900 COMBO session.
The combo is a device in its own right (Cory's naming from the Manager
project): the pair measured as a throughput device - per round, one
2048^3 GEMM of the type's semantics runs on the CPU (numpy carriers)
and one concurrently on the iGPU (torch carriers, venv-torch62 route);
the cell reports aggregate TF = 2 problems / joint wall, and the
worse side's error vs the FP64 anchor. Both sides use identical
quantized operands. Serial vs other devices; concurrent WITHIN the
pair is the combo's definition. Saves cells_job13.json."""
import json, os, subprocess, sys, threading, time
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
from decimal import Context, Decimal

def hb(msg):
    print(f"[hb {time.strftime('%H:%M:%S')}] {msg}", flush=True)

def run(cmd, **kw):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, **kw)

for pat in ("llama-serve[r]", "ggml-rpc-serve[r]", "llama-benc[h]", "llama-cli", "proof120[1]"):
    run(f"pkill -f '{pat}'")

OUT = "~/discovery-9070xt"
sys.path.insert(0, OUT + "/kit")
os.chdir(OUT + "/kit")
import format_simulator as fs
import type_sweep as ts

ACT = "~/joe-link/activity.json"
TOTAL = [60]; DONE = [0]
def activity(working_on, state):
    try:
        with open(ACT, "w") as f:
            json.dump({"device": "cpu+igpu9900 (combo)", "working_on": working_on,
                       "started": time.strftime("%I:%M %p"), "state": state,
                       "progress": f"cell {DONE[0]} of {TOTAL[0]}"}, f)
    except Exception as e:
        hb(f"activity write failed: {e}")

DEV = "cuda"
A = np.load(OUT + "/A2048.npy"); B = np.load(OUT + "/B2048.npy")
CREF = np.load(OUT + "/Cref2048.npy")
M = N = K = 2048
CREF_NORM = float(np.sqrt(np.sum(CREF ** 2)))
Af = A.reshape(-1); Bf = B.reshape(-1)
FLOP2 = 2.0 * M * N * K

def cpu_gemm(Ac, Bc):
    return (Ac @ Bc).astype(np.float64)

def gpu_gemm(Ac, Bc):
    ta = torch.from_numpy(np.ascontiguousarray(Ac)).to(DEV)
    tb = torch.from_numpy(np.ascontiguousarray(Bc)).to(DEV)
    tc = ta @ tb
    torch.cuda.synchronize()
    return tc.cpu().numpy().astype(np.float64)

def pair_cell(Aq, Bq, cpu_dtype, gpu_dtype, reps=3):
    """One round = one GEMM per side, concurrent. Returns (agg TF, cpu err, gpu err)."""
    Ac = np.ascontiguousarray(Aq, dtype=cpu_dtype); Bc = np.ascontiguousarray(Bq, dtype=cpu_dtype)
    Ag = np.ascontiguousarray(Aq, dtype=gpu_dtype); Bg = np.ascontiguousarray(Bq, dtype=gpu_dtype)
    walls = []
    Ccpu = Cgpu = None
    for _ in range(reps):
        box = {}
        def gpu_side():
            box["c"] = gpu_gemm(Ag, Bg)
        th = threading.Thread(target=gpu_side)
        t0 = time.perf_counter()
        th.start()
        Ccpu = cpu_gemm(Ac, Bc)
        th.join()
        walls.append(time.perf_counter() - t0)
        Cgpu = box["c"]
    wall = sorted(walls)[len(walls) // 2]
    tf = 2 * FLOP2 / wall / 1e12
    ec = float(np.sqrt(np.sum((Ccpu - CREF) ** 2)) / CREF_NORM)
    eg = float(np.sqrt(np.sum((Cgpu - CREF) ** 2)) / CREF_NORM)
    return tf, ec, eg

cells = []
def record(name, route, tf, err, note, opq=None):
    DONE[0] += 1
    cells.append({"type": name, "route": route, "tf": tf, "err": err,
                  "operand_rel_rms": opq, "note": note})
    hb(f"CELL {name} [{route}] tf={tf} err={err}" + (f" opq={opq:.3e}" if opq is not None else "") + f" :: {note}")
    activity(f"{name} - {route}", "running")

def emu_cell(name, Aq, Bq, note, force=None):
    Aq = np.asarray(Aq, dtype=np.float64).reshape(A.shape)
    Bq = np.asarray(Bq, dtype=np.float64).reshape(B.shape)
    oq = float(np.sqrt(np.mean((Aq - A) ** 2)) / np.sqrt(np.mean(A ** 2)))
    hb(f"pair {name} (opq={oq:.3e})...")
    activity(f"{name} - combo pair measurement", "running")
    if force == "fp32":
        tf, ec, eg = pair_cell(Aq, Bq, np.float32, np.float32)
        record(name, "emulated combo split-batch (fp32 carriers both sides)", tf, max(ec, eg),
               note + f" [side errors: cpu {ec:.3e}, igpu {eg:.3e}]", opq=oq)
        return
    if force == "fp64":
        tf, ec, eg = pair_cell(Aq, Bq, np.float64, np.float64, reps=2)
        record(name, "emulated combo split-batch (fp64 carriers both sides)", tf, max(ec, eg),
               note + f" [side errors: cpu {ec:.3e}, igpu {eg:.3e}]", opq=oq)
        return
    if oq < 1e-6:
        tf, ec, eg = pair_cell(Aq, Bq, np.float64, np.float64)
        carriers = "fp64 carriers both sides"
    elif oq < 5e-4:
        tf, ec, eg = pair_cell(Aq, Bq, np.float32, np.float32)
        carriers = "fp32 carriers both sides"
    else:
        tf, ec, eg = pair_cell(Aq, Bq, np.float32, np.float16)
        carriers = "CPU fp32 carrier + iGPU fp16 carrier"
    record(name, f"emulated combo split-batch ({carriers})", tf, max(ec, eg),
           note + f" [side errors: cpu {ec:.3e}, igpu {eg:.3e}]", opq=oq)

# ---- headline types on raw operands ----
activity("fp32 - combo pair measurement", "running")
tf, ec, eg = pair_cell(A, B, np.float32, np.float32)
record("fp32", "emulated combo split-batch (fp32 carriers both sides)", tf, max(ec, eg),
       f"the pair's fp32: concurrent 2048^3 GEMMs, CPU numpy + iGPU torch [side errors: cpu {ec:.3e}, igpu {eg:.3e}]")
tf, ec, eg = pair_cell(A, B, np.float64, np.float64, reps=2)
record("fp64", "emulated combo split-batch (fp64 carriers both sides)", tf, max(ec, eg),
       f"the pair's fp64 [side errors: cpu {ec:.3e}, igpu {eg:.3e}]")
A16q = A.astype(np.float16).astype(np.float64); B16q = B.astype(np.float16).astype(np.float64)
tf, ec, eg = pair_cell(A16q, B16q, np.float32, np.float16)
record("fp16", "emulated combo split-batch (fp16-grid operands; CPU fp32 carrier + iGPU fp16 carrier)", tf, max(ec, eg),
       f"fp16-grid operands executed by the pair [side errors: cpu {ec:.3e}, igpu {eg:.3e}]")
def to_bf16_vals(x):
    u = x.astype(np.float32).view(np.uint32)
    lsb = (u >> 16) & 1
    codes = ((u + 0x7FFF + lsb) >> 16).astype(np.uint32)
    return (codes << 16).view(np.float32).astype(np.float64)
emu_cell("bf16", to_bf16_vals(Af).reshape(A.shape), to_bf16_vals(Bf).reshape(B.shape),
         "bf16-grid operands executed by the pair")

# complex trio: CPU numpy complex + iGPU real decomposition, timed as a pair
CREF_CR = A @ B - B @ A; CREF_CI = A @ A + B @ B
CNORM = float(np.sqrt(np.sum(CREF_CR ** 2 + CREF_CI ** 2)))
def pair_complex(Xr, Xi, Yr, Yi, cpu_dtype, gpu_dtype, label):
    def cpu_side():
        X = (Xr + 1j * Xi).astype(cpu_dtype); Y = (Yr + 1j * Yi).astype(cpu_dtype)
        return X @ Y
    def gpu_side():
        txr = torch.from_numpy(np.ascontiguousarray(Xr, dtype=gpu_dtype)).to(DEV)
        tyr = torch.from_numpy(np.ascontiguousarray(Yr, dtype=gpu_dtype)).to(DEV)
        txi = torch.from_numpy(np.ascontiguousarray(Xi, dtype=gpu_dtype)).to(DEV)
        tyi = torch.from_numpy(np.ascontiguousarray(Yi, dtype=gpu_dtype)).to(DEV)
        Cr = txr @ tyr - txi @ tyi; Ci = txr @ tyi + txi @ tyr
        torch.cuda.synchronize()
        return Cr.cpu().numpy().astype(np.float64) + 1j * Ci.cpu().numpy().astype(np.float64)
    walls = []
    for _ in range(3):
        box = {}
        th = threading.Thread(target=lambda: box.__setitem__("c", gpu_side()))
        t0 = time.perf_counter(); th.start()
        Cc = cpu_side(); th.join()
        walls.append(time.perf_counter() - t0)
        Cg = box["c"]
    wall = sorted(walls)[1]
    tf = 2 * (8.0 * M * N * K) / wall / 1e12
    def ce(Cx):
        return float(np.sqrt(np.sum((Cx.real - CREF_CR) ** 2 + (Cx.imag - CREF_CI) ** 2)) / CNORM)
    record(label, "emulated combo split-batch (CPU numpy complex + iGPU real decomposition)", tf,
           max(ce(Cc), ce(Cg)), f"complex pair [side errors: cpu {ce(Cc):.3e}, igpu {ce(Cg):.3e}]")
pair_complex(A, B, B, A, np.complex64, np.float32, "complex_fp32")
pair_complex(A, B, B, A, np.complex128, np.float64, "complex_fp64")
pair_complex(A16q, B16q, B16q, A16q, np.complex64, np.float32, "complex_fp16")

# ---- emulated set ----
def q_float(x, layout): return fs._quantize_array(x, layout)
def q_spec(x, spec): return np.asarray(fs.quantize_spec(list(x), spec), dtype=np.float64)
for nm in ("fp4_e2m1", "fp6_e3m2", "fp6_e2m3", "fp8_e4m3_fnuz", "fp8_e5m2_fnuz", "fp16_arm_alt"):
    layout = fs.candidate_from_registry(nm)
    emu_cell(nm, q_float(Af, layout).reshape(A.shape), q_float(Bf, layout).reshape(B.shape),
             "kit registry layout, vectorized quantizer; pair carriers")
for nm, e, m, sem in (("fp8_e4m3", 4, 3, {"overflow": "clamp", "top_field": "fn"}), ("fp8_e5m2", 5, 2, {})):
    layout = {"name": nm, "exponent": e, "mantissa": m}; layout.update(sem)
    maxfin = fs.max_finite(layout)
    def qs(x, layout=layout, maxfin=maxfin):
        s = float(np.max(np.abs(x))) / maxfin
        return fs._quantize_array(x / s, layout) * s
    emu_cell(nm, qs(A), qs(B), "per-tensor scaled FP8 grid (the type's real usage), kit quantizer; pair carriers")
emu_cell("tf32", q_float(Af, {"name": "tf32", "exponent": 8, "mantissa": 10}).reshape(A.shape),
         q_float(Bf, {"name": "tf32", "exponent": 8, "mantissa": 10}).reshape(B.shape),
         "mantissa-rounded operands; pair carriers")
emu_cell("fp80_x87", Af.astype(np.longdouble).astype(np.float64).reshape(A.shape),
         Bf.astype(np.longdouble).astype(np.float64).reshape(B.shape), "operands rounded through x87 80-bit longdouble; pair carriers")
emu_cell("fp128", Af.reshape(A.shape), Bf.reshape(B.shape), "fp128-grid quantization is identity on float64 data; pair carriers")
for nm, digits, emax in (("decimal32", 7, 96), ("decimal64", 16, 384), ("decimal128", 34, 6144)):
    ctx = Context(prec=digits, Emax=emax, Emin=-emax)
    def dq(x, ctx=ctx):
        return np.array([float(ctx.plus(Decimal(float(v)))) for v in x], dtype=np.float64)
    emu_cell(nm, dq(Af).reshape(A.shape), dq(Bf).reshape(B.shape), f"decimal module, {digits} significant digits; pair carriers")
for nm, bits, signed in (("int4", 4, True), ("int8", 8, True), ("uint8", 8, False), ("int16", 16, True),
                         ("uint16", 16, False), ("int32", 32, True), ("uint32", 32, False),
                         ("int64", 64, True), ("uint64", 64, False)):
    spec = {"kind": "int", "name": nm, "bits": bits, "signed": signed}
    emu_cell(nm, q_spec(Af, spec).reshape(A.shape), q_spec(Bf, spec).reshape(B.shape),
             "kit per-tensor symmetric int quantization semantics; pair carriers")
inc_names, inc_specs = ts.brief_incumbents()
spec_by_name = {s["name"]: s for s in inc_specs}
emu_cell("mxfp4", q_spec(Af, spec_by_name["mxfp4"]).reshape(A.shape),
         q_spec(Bf, spec_by_name["mxfp4"]).reshape(B.shape), "kit MXFP4 spec; pair carriers")
emu_cell("mxint8", q_spec(Af, spec_by_name["mxint8"]).reshape(A.shape),
         q_spec(Bf, spec_by_name["mxint8"]).reshape(B.shape), "kit MXINT8 spec; pair carriers")
mxfp8 = {"kind": "block", "name": "mxfp8", "element": {"name": "f8_e4m3", "exponent": 4, "mantissa": 3},
         "block_size": 32, "scale": "e8m0"}
emu_cell("mxfp8", q_spec(Af, mxfp8).reshape(A.shape), q_spec(Bf, mxfp8).reshape(B.shape), "e4m3 element variant; pair carriers")
mxfp6 = {"kind": "block", "name": "mxfp6", "element": {"name": "f6_e3m2", "exponent": 3, "mantissa": 2},
         "block_size": 32, "scale": "e8m0"}
emu_cell("mxfp6", q_spec(Af, mxfp6).reshape(A.shape), q_spec(Bf, mxfp6).reshape(B.shape), "e3m2 element variant; pair carriers")
nvfp4 = {"kind": "block", "name": "nvfp4", "element": {"name": "f4_e2m1", "exponent": 2, "mantissa": 1},
         "block_size": 16, "scale": "fp8_e4m3"}
emu_cell("nvfp4", q_spec(Af, nvfp4).reshape(A.shape), q_spec(Bf, nvfp4).reshape(B.shape),
         "kit block spec with FP8 E4M3 block scales; per-tensor FP32 scale not expressible - error is an upper bound; pair carriers")

# ---- ISA rows ----
spec8 = {"kind": "int", "name": "int8", "bits": 8, "signed": True}
hb("quantizing int8 operands for ISA rows...")
Aq8 = np.asarray(fs.quantize_spec(list(Af), spec8), dtype=np.float64).reshape(A.shape)
Bq8 = np.asarray(fs.quantize_spec(list(Bf), spec8), dtype=np.float64).reshape(B.shape)
for nm, sem in (("cpu_int8_vnni_vector", "VNNI semantics: groups of 4 int8 multiply-accumulate into one int32. "),
                ("amx_tile_int8", "AMX tile semantics: int8 tile outer products accumulate into int32 tiles. "),
                ("neon_int8_vector", "NEON SDOT semantics: groups of 4 int8 dot into int32 lanes. "),
                ("arm_int8_dot_vector", "ARM int8 dot-product semantics. "),
                ("mve_int8_vector", "MVE integer-vector semantics. ")):
    emu_cell(nm, Aq8, Bq8, sem + "int8-grid operands on the pair's carriers")
for nm, sem in (("neon_fp32_vector", "NEON fp32 vector semantics. "),
                ("sve_fp32_vector", "SVE fp32 vector semantics. "),
                ("sme_za_tile_fp32", "SME ZA tile semantics. "),
                ("mve_fp32_vector", "MVE fp32 vector semantics. ")):
    emu_cell(nm, A.astype(np.float32), B.astype(np.float32), sem + "fp32 elements with vector FMA accumulation on the pair's fp32 carriers", force="fp32")
for nm, sem in (("avx512_fp16_vector", "AVX512-FP16 semantics. "),
                ("neon_fp16_vector", "NEON fp16 vector semantics. "),
                ("mve_fp16_vector", "MVE fp16 vector semantics. ")):
    emu_cell(nm, A16q, B16q, sem + "fp16 elements with fp32 accumulation; fp16-grid operands on the pair's carriers")
ABF = to_bf16_vals(A); BBF = to_bf16_vals(B)
for nm, sem in (("cpu_bf16_dot_vector", "AVX512-BF16 dot semantics. "),
                ("amx_tile_bf16", "AMX tile semantics (bf16). "),
                ("arm_bf16_dot_vector", "ARM bf16 dot-product semantics. ")):
    emu_cell(nm, ABF, BBF, sem + "bf16 elements with fp32 accumulation; bf16-grid operands on the pair's carriers")
for nm, sem in (("neon_fp64_vector", "NEON fp64 vector semantics. "),
                ("sve_fp64_vector", "SVE fp64 vector semantics. ")):
    emu_cell(nm, A, B, sem + "fp64 elements with vector FMA accumulation on the pair's fp64 carriers", force="fp64")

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
             "discovery candidate - hardware run (combo)")
emu_cell("house_F4-X1_f4_e1m2", q_float(Af, {"name": "f4_e1m2", "exponent": 1, "mantissa": 2}).reshape(A.shape),
         q_float(Bf, {"name": "f4_e1m2", "exponent": 1, "mantissa": 2}).reshape(B.shape),
         "house F4-X1 plain float - hardware run (combo)")
emu_cell("cand_f16_e4m11", q_float(Af, {"name": "f16_e4m11", "exponent": 4, "mantissa": 11}).reshape(A.shape),
         q_float(Bf, {"name": "f16_e4m11", "exponent": 4, "mantissa": 11}).reshape(B.shape),
         "16-bit candidate that beat fp16 in the sweep (combo)")

json.dump(cells, open(OUT + "/cells_job13.json", "w"), indent=1)
activity(f"combo session complete - {len(cells)} cells banked", "done")
hb(f"cells_job13.json written ({len(cells)} cells); JOB13 DONE")
