#!/usr/bin/env python3
"""Discovery grid - job 9f: 9900X3D ISA-composite rows as EMULATIONS.
Per the charter correction (Dec 12, 6:58 PM): each ISA type's semantics
(element format + accumulation rule) measured on this device's carrier
pipes (numpy/OpenBLAS - the CPU session's engine; BLIS ctypes routes
segfault, diag job09g). Fast-first: int8-dot rows, fp32 rows, fp16/
bf16-grid rows, fp64 rows last. Saves cells_job09f.json."""
import json, os, sys, time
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
TOTAL = 17
_done = [0]
def activity(working_on, state):
    try:
        with open(ACT, "w") as f:
            json.dump({"device": "9900X3D (cpu)", "working_on": working_on,
                       "started": time.strftime("%I:%M %p"), "state": state,
                       "progress": f"row {_done[0]} of {TOTAL}"}, f)
    except Exception as e:
        hb(f"activity write failed: {e}")

A = np.load(OUT + "/A2048.npy"); B = np.load(OUT + "/B2048.npy")
CREF = np.load(OUT + "/Cref2048.npy")
M = N = K = 2048
CREF_NORM = float(np.sqrt(np.sum(CREF ** 2)))
Af = A.reshape(-1); Bf = B.reshape(-1)

def gemm(Ac, Bc, reps):
    Ac = np.ascontiguousarray(Ac); Bc = np.ascontiguousarray(Bc)
    Ac @ Bc
    t0 = time.perf_counter()
    for _ in range(reps):
        C = Ac @ Bc
    dt = (time.perf_counter() - t0) / reps
    return C.astype(np.float64), 2.0 * M * N * K / dt / 1e12

def err_of(C):
    return float(np.sqrt(np.sum((C - CREF) ** 2)) / CREF_NORM)

cells = []
def record(name, route, tf, err, note):
    _done[0] += 1
    cells.append({"type": name, "route": route, "tf": tf, "err": err, "note": note})
    hb(f"CELL {name} [{route}] tf={tf} err={err} :: {note}")
    activity(f"{name} - emulated (ISA semantics)", "running")

# int8-dot rows: int8-grid operands (kit per-tensor symmetric), fp32 carrier
spec8 = {"kind": "int", "name": "int8", "bits": 8, "signed": True}
hb("quantizing int8 operands...")
Aq8 = np.asarray(fs.quantize_spec(list(Af), spec8), dtype=np.float64).reshape(A.shape).astype(np.float32)
Bq8 = np.asarray(fs.quantize_spec(list(Bf), spec8), dtype=np.float64).reshape(B.shape).astype(np.float32)
INT8_SEM = ("int8 elements with dot-product accumulation into int32 (the type's accumulation rule), emulated on the "
            "CPU's fp32 GEMM carrier over int8-grid operands (fp32 accumulation of these magnitudes is exact to the "
            "same products; the measured error is the type's quantization error)")
for nm, sem in (("cpu_int8_vnni_vector", "VNNI semantics: groups of 4 int8 multiply-accumulate into one int32. NOTE: avx512_vnni is present in this CPU's silicon (recon job09a flags) - this cell measures the TYPE's semantics via the installed stack's carrier because no VNNI library route is installed (torch absent). "),
                ("amx_tile_int8", "AMX tile semantics: int8 tile outer products accumulate into int32 tiles (AMX is Intel-only; absent from this AMD CPU as an instruction - the type's semantics are what is measured). "),
                ("neon_int8_vector", "NEON SDOT semantics: groups of 4 int8 dot into int32 lanes. "),
                ("arm_int8_dot_vector", "ARM int8 dot-product semantics: int8 elements accumulate into int32. "),
                ("mve_int8_vector", "MVE integer-vector semantics: int8 elements accumulate into int32. ")):
    activity(f"{nm} - emulated (ISA semantics)", "running")
    C, tf = gemm(Aq8, Bq8, 10)
    record(nm, "emulated int8-dot semantics -> fp32 GEMM carrier (int8-grid operands)", tf, err_of(C), sem + INT8_SEM)

FP32_SEM = "fp32 elements with vector FMA accumulation - the type's semantics on the CPU's fp32 GEMM carrier"
for nm, sem in (("neon_fp32_vector", "NEON fp32 vector semantics. "),
                ("sve_fp32_vector", "SVE fp32 vector semantics (predicated vector FMA). "),
                ("sme_za_tile_fp32", "SME ZA tile semantics: fp32 outer-product accumulation into the ZA tile. "),
                ("mve_fp32_vector", "MVE fp32 vector semantics. ")):
    C, tf = gemm(A.astype(np.float32), B.astype(np.float32), 10)
    record(nm, "emulated fp32-vector semantics -> fp32 GEMM carrier", tf, err_of(C), sem + FP32_SEM)

A16q = A.astype(np.float16).astype(np.float32); B16q = B.astype(np.float16).astype(np.float32)
FP16_SEM = "fp16 elements with fp32 accumulation, on the CPU's fp32 GEMM carrier over fp16-grid operands"
for nm, sem in (("avx512_fp16_vector", "AVX512-FP16 semantics: fp16 vector arithmetic with fp32-accumulating FMA forms. NOTE: avx512_fp16 was NOT among this CPU's cpuinfo flags in the recon - the semantics are measured via the carrier regardless. "),
                ("neon_fp16_vector", "NEON fp16 vector semantics. "),
                ("mve_fp16_vector", "MVE fp16 vector semantics. ")):
    C, tf = gemm(A16q, B16q, 10)
    record(nm, "emulated fp16-vector semantics -> fp32 GEMM carrier (fp16-grid operands)", tf, err_of(C), sem + FP16_SEM)

def to_bf16_vals(x):
    u = x.astype(np.float32).view(np.uint32)
    lsb = (u >> 16) & 1
    codes = ((u + 0x7FFF + lsb) >> 16).astype(np.uint32)
    return (codes << 16).view(np.float32)
ABF = to_bf16_vals(A); BBF = to_bf16_vals(B)
BF16_SEM = "bf16 elements with fp32 accumulation, on the CPU's fp32 GEMM carrier over bf16-grid operands"
for nm, sem in (("cpu_bf16_dot_vector", "AVX512-BF16 dot semantics: pairs of bf16 multiply-accumulate into fp32. NOTE: avx512_bf16 IS present in this CPU's silicon (recon flags) - measured via the carrier because no BF16 library route is installed (torch absent). "),
                ("amx_tile_bf16", "AMX tile semantics: bf16 tile outer products accumulate into fp32 tiles (AMX is Intel-only as an instruction). "),
                ("arm_bf16_dot_vector", "ARM bf16 dot-product semantics: bf16 elements accumulate into fp32. ")):
    C, tf = gemm(ABF, BBF, 10)
    record(nm, "emulated bf16-dot semantics -> fp32 GEMM carrier (bf16-grid operands)", tf, err_of(C), sem + BF16_SEM)

FP64_SEM = "fp64 elements with vector FMA accumulation - the type's semantics on the CPU's fp64 GEMM carrier"
for nm, sem in (("neon_fp64_vector", "NEON fp64 vector semantics. "),
                ("sve_fp64_vector", "SVE fp64 vector semantics. ")):
    C, tf = gemm(A, B, 5)
    record(nm, "emulated fp64-vector semantics -> fp64 GEMM carrier", tf, err_of(C), sem + FP64_SEM)

json.dump(cells, open(OUT + "/cells_job09f.json", "w"), indent=1)
activity("CPU ISA emulation rows complete", "done")
hb(f"cells_job09f.json written ({len(cells)} cells); JOB9F DONE")
