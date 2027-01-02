#!/usr/bin/env python3
"""Discovery grid - ISA-composite rows as EMULATIONS (gfx1201), v2.
v1 (job11) used probe1010's mode names (hgrid/igrid) against probe1201,
whose source (gemm_probe.cpp) only knows "grid": unknown modes fall
into the synthetic scan branch and write no C file - v1 banked nothing
and promoted nothing. This version uses probe1201's real modes:
grid (hipblasLt, --dtype fp32/int8), dgemm. Int8 rows: per-tensor
quantized codes through grid/int8 (int32 accumulation - the types' own
accumulation rule), scales folded back in-job.
Charter correction (Dec 12, 6:58 PM): each ISA type's semantics
(element format + accumulation rule) measured on this device's pipes.
Fast-first: int8-dot rows, fp32-carrier rows, fp16/bf16-grid rows,
fp64 rows last. Saves cells_job11e.json."""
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

ARCH = "gfx1201"
DEVLABEL = "9070 XT (gfx1201)"
OUT = "~/discovery-9070xt"
EMU = OUT + "/emuisa1201"
os.makedirs(EMU, exist_ok=True)
PROBE = OUT + "/probe1201"
ENV = "LD_LIBRARY_PATH=/opt/rocm/lib "

ACT = "~/joe-link/activity.json"
TOTAL = 17
_done = [0]
def activity(working_on, state):
    try:
        with open(ACT, "w") as f:
            json.dump({"device": DEVLABEL, "working_on": working_on,
                       "started": time.strftime("%I:%M %p"), "state": state,
                       "progress": f"row {_done[0]} of {TOTAL}"}, f)
    except Exception as e:
        hb(f"activity write failed: {e}")

A = np.load(OUT + "/A2048.npy"); B = np.load(OUT + "/B2048.npy")
CREF = np.load(OUT + "/Cref2048.npy")
M = N = K = 2048
CREF_NORM = float(np.sqrt(np.sum(CREF ** 2)))

def probe(args):
    r = run(ENV + PROBE + f" --arch {ARCH} " + args)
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

def gemm_grid(dtype, Apath, Bpath, Cpath, reps=10):
    if os.path.exists(Cpath): os.remove(Cpath)
    tf = probe(f"--mode grid --dtype {dtype} --a {Apath} --b {Bpath} --c {Cpath} --reps {reps}")
    if tf is None or not os.path.exists(Cpath):
        return None, None
    dt = {"fp32": np.float32, "fp64": np.float64}[dtype]
    C = np.fromfile(Cpath, dtype=dt).reshape(N, M).T.astype(np.float64)
    return tf, float(np.sqrt(np.sum((C - CREF) ** 2)) / CREF_NORM)

cells = []
def record(name, route, tf, err, note):
    _done[0] += 1
    cells.append({"type": name, "route": route, "tf": tf, "err": err, "note": note})
    hb(f"CELL {name} [{route}] tf={tf} err={err} :: {note}")
    activity(f"{name} - emulated (ISA semantics)", "running")

A32 = EMU + "/A32.bin"; B32 = EMU + "/B32.bin"
A.astype(np.float32).tofile(A32); B.astype(np.float32).tofile(B32)
A64 = EMU + "/A64.bin"; B64 = EMU + "/B64.bin"
A.tofile(A64); B.tofile(B64)
A16q = EMU + "/A16q32.bin"; B16q = EMU + "/B16q32.bin"
A.astype(np.float16).astype(np.float32).tofile(A16q); B.astype(np.float16).astype(np.float32).tofile(B16q)
def to_bf16_vals(x):
    u = x.astype(np.float32).view(np.uint32)
    lsb = (u >> 16) & 1
    codes = ((u + 0x7FFF + lsb) >> 16).astype(np.uint32)
    return (codes << 16).view(np.float32)
ABF = EMU + "/ABF32.bin"; BBF = EMU + "/BBF32.bin"
to_bf16_vals(A).tofile(ABF); to_bf16_vals(B).tofile(BBF)
A8 = EMU + "/A8i.bin"; B8 = EMU + "/B8i.bin"; C8 = EMU + "/C8i.bin"
sA = float(np.max(np.abs(A))) / 127.0; sB = float(np.max(np.abs(B))) / 127.0
np.round(A / sA).astype(np.int8).tofile(A8); np.round(B / sB).astype(np.int8).tofile(B8)

INT8_SEM = "int8 elements, dot-product accumulation into int32 (the type's accumulation rule), executed on this device's int8 GEMM pipe with per-tensor symmetric quantization"
for nm, sem in (("cpu_int8_vnni_vector", "VNNI semantics: groups of 4 int8 multiply-accumulate into one int32 per group. "),
                ("amx_tile_int8", "AMX tile semantics: int8 tile outer products accumulate into int32 tiles. "),
                ("neon_int8_vector", "NEON SDOT semantics: groups of 4 int8 dot into int32 lanes. "),
                ("arm_int8_dot_vector", "ARM int8 dot-product semantics: int8 elements accumulate into int32. "),
                ("mve_int8_vector", "MVE integer-vector semantics: int8 elements accumulate into int32. ")):
    activity(f"{nm} - emulated (ISA semantics)", "running")
    if os.path.exists(C8): os.remove(C8)
    tf = probe(f"--mode grid --dtype int8 --a {A8} --b {B8} --c {C8} --reps 10")
    err = None
    if tf is not None and os.path.exists(C8):
        Ci = np.fromfile(C8, dtype=np.int32).reshape(N, M).T.astype(np.float64) * (sA * sB)
        err = float(np.sqrt(np.sum((Ci - CREF) ** 2)) / CREF_NORM)
        hb(f"int8 sanity: C rms={float(np.sqrt(np.mean(Ci**2))):.4f} vs Cref rms={float(np.sqrt(np.mean(CREF**2))):.4f}")
    record(nm, "emulated int8-dot semantics -> int8 GEMM pipe (int32 accumulation)", tf, err, sem + INT8_SEM)

FP32_SEM = "fp32 elements with vector FMA accumulation - the type's semantics executed on this device's fp32 GEMM carrier (not the foreign instruction)"
for nm, sem in (("neon_fp32_vector", "NEON fp32 vector semantics. "),
                ("sve_fp32_vector", "SVE fp32 vector semantics (predicated vector FMA). "),
                ("sme_za_tile_fp32", "SME ZA tile semantics: fp32 outer-product accumulation into the ZA tile. "),
                ("mve_fp32_vector", "MVE fp32 vector semantics. ")):
    tf, err = gemm_grid("fp32", A32, B32, EMU + "/C32.bin")
    record(nm, "emulated fp32-vector semantics -> fp32 GEMM carrier", tf, err, sem + FP32_SEM)

FP16_SEM = "fp16 elements with fp32 accumulation (the vector types' accumulation rule), executed on this device's fp32 GEMM carrier over fp16-grid operands"
for nm, sem in (("avx512_fp16_vector", "AVX512-FP16 semantics: fp16 vector arithmetic with fp32-accumulating FMA forms. "),
                ("neon_fp16_vector", "NEON fp16 vector semantics: fp16 elements, fp32 accumulation. "),
                ("mve_fp16_vector", "MVE fp16 vector semantics: fp16 elements, fp32 accumulation. ")):
    tf, err = gemm_grid("fp32", A16q, B16q, EMU + "/C16q.bin")
    record(nm, "emulated fp16-vector semantics -> fp32 GEMM carrier (fp16-grid operands)", tf, err, sem + FP16_SEM)

BF16_SEM = "bf16 elements with fp32 accumulation (the dot-product types' accumulation rule), executed on this device's fp32 GEMM carrier over bf16-grid operands"
for nm, sem in (("cpu_bf16_dot_vector", "AVX512-BF16 dot semantics: pairs of bf16 multiply-accumulate into fp32. "),
                ("amx_tile_bf16", "AMX tile semantics: bf16 tile outer products accumulate into fp32 tiles. "),
                ("arm_bf16_dot_vector", "ARM bf16 dot-product semantics: bf16 elements accumulate into fp32. ")):
    tf, err = gemm_grid("fp32", ABF, BBF, EMU + "/CBF.bin")
    record(nm, "emulated bf16-dot semantics -> fp32 GEMM carrier (bf16-grid operands)", tf, err, sem + BF16_SEM)

FP64_SEM = "fp64 elements with vector FMA accumulation - the type's semantics executed on this device's fp64 GEMM carrier"
for nm, sem in (("neon_fp64_vector", "NEON fp64 vector semantics. "),
                ("sve_fp64_vector", "SVE fp64 vector semantics. ")):
    if os.path.exists(EMU + "/C64.bin"): os.remove(EMU + "/C64.bin")
    tf = probe(f"--mode dgemm --dtype fp64 --a {A64} --b {B64} --c {EMU}/C64.bin --reps 5")
    err = None
    if tf is not None and os.path.exists(EMU + "/C64.bin"):
        C = np.fromfile(EMU + "/C64.bin", dtype=np.float64).reshape(N, M).T.astype(np.float64)
        err = float(np.sqrt(np.sum((C - CREF) ** 2)) / CREF_NORM)
    record(nm, "emulated fp64-vector semantics -> fp64 GEMM carrier", tf, err, sem + FP64_SEM)

json.dump(cells, open(OUT + "/cells_job11e.json", "w"), indent=1)
activity("ISA emulation rows complete", "done")
hb(f"cells_job11e.json written ({len(cells)} cells); JOB11E DONE")
