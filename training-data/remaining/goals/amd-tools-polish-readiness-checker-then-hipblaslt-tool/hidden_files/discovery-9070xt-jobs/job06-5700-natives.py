#!/usr/bin/env python3
"""Discovery grid - job 6: RX 5700 XT (gfx1010) NATIVE session.
Builds gemm_probe1010 (gemm_probe + hgrid mode) for gfx1010, linked
against the Stage-12 hipBLASLt install (~/hipblaslt-gfx1010-install)
with the from-source rocBLAS (~/rocblas-gfx1010-install) first in the
library path. Measures the native grid cells at 2048^3 on the real
operands: fp16/bf16/fp32 (hipblasLt grid, hipblas hgrid fallback),
fp64 (rocBLAS dgemm - never directly measured before), tf32 (rocBLAS
math mode), int8, fp8 e4m3/e5m2 (heuristic expected to refuse),
complex fp32/fp64 (rocBLAS cgemm/zgemm). Errors graded vs Cref2048
(CPU FP64 anchor). Saves cells_job06.json. Maintains the watch-page
activity file per the standing order."""
import base64, json, os, subprocess, sys, time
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
OPS = OUT + "/operands"
EMU = OUT + "/emu1010"
os.makedirs(OPS, exist_ok=True); os.makedirs(EMU, exist_ok=True)
sys.path.insert(0, OUT + "/kit")
os.chdir(OUT + "/kit")
import format_simulator as fs

ACT = "~/joe-link/activity.json"
def activity(working_on, state):
    try:
        with open(ACT, "w") as f:
            json.dump({"device": "5700 XT (gfx1010)", "working_on": working_on,
                       "started": time.strftime("%I:%M %p"), "state": state}, f)
    except Exception as e:
        hb(f"activity write failed: {e}")

activity("5700 XT native session - building probe", "running")

# ---- inventory: find the install libraries ----
def findlib(root, soname):
    r = run(f"find {root} -name '{soname}' 2>/dev/null | head -3")
    return [l.strip() for l in r.stdout.splitlines() if l.strip()]

LT_LIBS = findlib("~/hipblaslt-gfx1010-install", "libhipblaslt.so*")
RB_LIBS = findlib("~/rocblas-gfx1010-install", "librocblas.so*")
hb(f"hipblaslt-1010 libs: {LT_LIBS}")
hb(f"rocblas-1010 libs: {RB_LIBS}")
LT_LIBDIR = os.path.dirname(LT_LIBS[0]) if LT_LIBS else ""
RB_LIBDIR = os.path.dirname(RB_LIBS[0]) if RB_LIBS else ""
if not LT_LIBDIR or not RB_LIBDIR:
    hb("INSTALL LIBS MISSING - stopping this session"); activity("5700 XT native session - install libs missing", "done"); sys.exit(1)
LDPATH = f"{LT_LIBDIR}:{RB_LIBDIR}:/opt/rocm/lib"
hb(f"LD path: {LDPATH}")

src = base64.b64decode("TRAINING_PAYLOAD payloads/6fbab34ee82905c3.b64.txt").decode()
open(OUT + "/gemm_probe1010.cpp", "w").write(src)
hb("compiling gemm_probe1010 for gfx1010 ...")
r = run(f"/opt/rocm/bin/hipcc -O3 --offload-arch=gfx1010 {OUT}/gemm_probe1010.cpp "
        f"-o {OUT}/probe1010 -I/opt/rocm/include -L{LT_LIBDIR} -L/opt/rocm/lib "
        f"-lhipblaslt -lhipblas -Wl,-rpath,{LT_LIBDIR}:{RB_LIBDIR}:/opt/rocm/lib 2>&1 | tail -20")
hb("compile output: " + (r.stdout.strip() or "(clean)"))
if not os.path.exists(OUT + "/probe1010"):
    hb("COMPILE FAILED - stopping this session"); activity("5700 XT native session - compile failed", "done"); sys.exit(1)

r = run("rocm-smi --showclocks --showpower 2>/dev/null | grep -E 'sclk|Average Graphics' | head -6")
hb("clocks at start: " + " | ".join(r.stdout.strip().splitlines()))

A = np.load(OUT + "/A2048.npy"); B = np.load(OUT + "/B2048.npy")
CREF = np.load(OUT + "/Cref2048.npy")
M = N = K = 2048
CREF_NORM = float(np.sqrt(np.sum(CREF ** 2)))
def err_of(C):
    return float(np.sqrt(np.sum((C - CREF) ** 2)) / CREF_NORM)
def save(name, arr):
    arr.tofile(f"{OPS}/{name}")
    return f"{OPS}/{name}"

save("A_fp16.bin", A.astype(np.float16)); save("B_fp16.bin", B.astype(np.float16))
def to_bf16(x):
    u = x.astype(np.float32).view(np.uint32)
    lsb = (u >> 16) & 1
    return ((u + 0x7FFF + lsb) >> 16).astype(np.uint16)
save("A_bf16.bin", to_bf16(A)); save("B_bf16.bin", to_bf16(B))
save("A_fp32.bin", A.astype(np.float32)); save("B_fp32.bin", B.astype(np.float32))
save("A_fp64.bin", A); save("B_fp64.bin", B)
def int8_codes(x):
    s = float(np.max(np.abs(x))) / 127.0
    return np.clip(np.round(x / s), -127, 127).astype(np.int8), s
A_i8, sA8 = int8_codes(A); B_i8, sB8 = int8_codes(B)
save("A_int8.bin", A_i8); save("B_int8.bin", B_i8)
hb(f"int8 scales: sA={sA8:.6e} sB={sB8:.6e}")

def fp8_encode(x, e, m, semantics):
    layout = {"name": "enc", "exponent": e, "mantissa": m}
    layout.update(semantics)
    maxfin = fs.max_finite(layout)
    s = float(np.max(np.abs(x))) / maxfin
    q = fs._quantize_array(x / s, layout)
    table = {}
    p = fs._params(layout)
    for byte in range(256):
        sign = -1.0 if (byte >> (e + m)) & 1 else 1.0
        field = (byte >> m) & ((1 << e) - 1)
        mant = byte & ((1 << m) - 1)
        if p["top_field"] == "reserved" and field == (1 << e) - 1:
            val = float("inf") if mant == 0 else float("nan")
        elif p["top_field"] == "fn" and field == (1 << e) - 1 and mant == (1 << m) - 1:
            val = float("nan")
        elif field == 0:
            val = sign * mant * 2.0 ** (1 - p["bias"] - m)
        else:
            val = sign * (1.0 + mant / 2.0 ** m) * 2.0 ** (field - p["bias"])
        if val == val and abs(val) != float("inf"):
            table[round(val, 12)] = byte
    keys = np.array(sorted(table.keys()))
    vals = np.array([table[k] for k in keys], dtype=np.uint8)
    idx = np.searchsorted(keys, np.round(q, 12))
    idx = np.clip(idx, 0, len(keys) - 1)
    chk = keys[idx[:1000]] - q[:1000]
    assert np.max(np.abs(chk)) < 1e-9, f"fp8 encode mismatch {np.max(np.abs(chk))}"
    return vals[idx].astype(np.uint8), s

A_e43, sA43 = fp8_encode(A, 4, 3, {"overflow": "clamp", "top_field": "fn"})
B_e43, sB43 = fp8_encode(B, 4, 3, {"overflow": "clamp", "top_field": "fn"})
save("A_fp8e4m3.bin", A_e43); save("B_fp8e4m3.bin", B_e43)
A_e52, sA52 = fp8_encode(A, 5, 2, {})
B_e52, sB52 = fp8_encode(B, 5, 2, {})
save("A_fp8e5m2.bin", A_e52); save("B_fp8e5m2.bin", B_e52)
hb(f"fp8 scales: e4m3 sA={sA43:.6e} sB={sB43:.6e}; e5m2 sA={sA52:.6e} sB={sB52:.6e}")

PROBE = OUT + "/probe1010"
ENV = f"LD_LIBRARY_PATH={LDPATH} "
def probe(args):
    r = run(ENV + PROBE + " --arch gfx1010 " + args)
    out = r.stdout + r.stderr
    tf = None
    for line in out.splitlines():
        if line.startswith("RESULT"):
            for tok in line.split():
                if tok.startswith("tf="):
                    try: tf = float(tok[3:])
                    except ValueError: pass
    return out, tf, r.returncode

def read_c(path, dtype):
    raw = np.fromfile(path, dtype=dtype)
    return raw.reshape(N, M).T.astype(np.float64)

cells = []
def cell(name, route, args, cfile, cdtype, post=None):
    activity(f"{name} - {route}", "running")
    if cfile and os.path.exists(cfile):
        os.remove(cfile)
    out, tf, rc = probe(args)
    err = None
    if cfile and os.path.exists(cfile):
        C = read_c(cfile, cdtype)
        if post is not None:
            C = post(C)
        err = err_of(C)
    resline = next((l for l in out.splitlines() if l.startswith("RESULT")), "")
    cells.append({"type": name, "route": route, "tf": tf, "err": err, "rc": rc, "result": resline})
    hb(f"CELL {name} [{route}] tf={tf} err={err} rc={rc} :: {resline}")
    for line in out.splitlines():
        if line.startswith(("DEVICE", "USING", "HEURISTIC", "FP8 scale", "TF32", "FATAL")):
            hb("  " + line)
    return tf

def lt_then_hgrid(name, dtype, afile, bfile, cfile, post=None):
    """hipblasLt grid first; if it refuses/fails, hipblas hgrid (rocBLAS)."""
    tf = cell(name, f"native hipblasLt-1010 grid ({dtype})",
              f"--mode grid --dtype {dtype} --a {OPS}/{afile} --b {OPS}/{bfile} --c {cfile} --reps 20",
              cfile, np.int32 if dtype == "int8" else np.float32, post=post)
    if tf is None or tf < 0:
        hb(f"{name}: hipblasLt route produced no number - falling back to hipblas hgrid (rocBLAS-1010)")
        cell(name + " [hgrid]", f"native hipblas/rocBLAS-1010 GemmEx ({dtype})",
             f"--mode hgrid --dtype {dtype} --a {OPS}/{afile} --b {OPS}/{bfile} --c {cfile} --reps 20",
             cfile, np.int32 if dtype == "int8" else np.float32, post=post)

C16 = EMU + "/C_fp16.bin"; CB16 = EMU + "/C_bf16.bin"; C32 = EMU + "/C_fp32.bin"
C64 = EMU + "/C_fp64.bin"; CI8 = EMU + "/C_int8.bin"
CE43 = EMU + "/C_fp8e4m3.bin"; CE52 = EMU + "/C_fp8e5m2.bin"; CTF = EMU + "/C_tf32.bin"

lt_then_hgrid("fp16", "fp16", "A_fp16.bin", "B_fp16.bin", C16)
lt_then_hgrid("bf16", "bf16", "A_bf16.bin", "B_bf16.bin", CB16)
lt_then_hgrid("fp32", "fp32", "A_fp32.bin", "B_fp32.bin", C32)
cell("fp64", "native rocBLAS-1010 dgemm (hipblas frontend)",
     f"--mode dgemm --a {OPS}/A_fp64.bin --b {OPS}/B_fp64.bin --c {C64} --reps 10", C64, np.float64)
cell("tf32", "rocBLAS-1010 GemmEx TF32 math mode",
     f"--mode tf32 --a {OPS}/A_fp32.bin --b {OPS}/B_fp32.bin --c {CTF} --reps 20", CTF, np.float32)
lt_then_hgrid("int8", "int8", "A_int8.bin", "B_int8.bin", CI8, post=lambda C: C * (sA8 * sB8))
cell("fp8_e4m3", "native hipblasLt-1010 fp8 attempt (per-tensor scales)",
     f"--mode grid --dtype fp8e4m3 --a {OPS}/A_fp8e4m3.bin --b {OPS}/B_fp8e4m3.bin --c {CE43} --reps 20 --ascale {sA43} --bscale {sB43}",
     CE43, np.float32)
cell("fp8_e5m2", "native hipblasLt-1010 fp8 attempt (per-tensor scales)",
     f"--mode grid --dtype fp8e5m2 --a {OPS}/A_fp8e5m2.bin --b {OPS}/B_fp8e5m2.bin --c {CE52} --reps 20 --ascale {sA52} --bscale {sB52}",
     CE52, np.float32)

# complex natives via rocBLAS-1010
A_c = (A + 1j * B).astype(np.complex128); B_c = (B + 1j * A).astype(np.complex128)
CREF_C = A_c @ B_c
CNORM = float(np.sqrt(np.sum(np.abs(CREF_C) ** 2)))
def cell_complex(name, mode, Af_c, Bf_c, dtype):
    activity(f"{name} - native rocBLAS-1010 {mode}", "running")
    pa = f"{EMU}/Ac.bin"; pb = f"{EMU}/Bc.bin"; pc = f"{EMU}/Cc.bin"
    if os.path.exists(pc): os.remove(pc)
    Af_c.astype(dtype).tofile(pa); Bf_c.astype(dtype).tofile(pb)
    out, tf, rc = probe(f"--mode {mode} --a {pa} --b {pb} --c {pc} --reps 10")
    err = None
    if os.path.exists(pc):
        raw = np.fromfile(pc, dtype=dtype)
        C = raw.reshape(N, M).T.astype(np.complex128)
        err = float(np.sqrt(np.sum(np.abs(C - CREF_C) ** 2)) / CNORM)
    resline = next((l for l in out.splitlines() if l.startswith("RESULT")), "")
    cells.append({"type": name, "route": f"native rocBLAS-1010 {mode}", "tf": tf, "err": err, "rc": rc, "result": resline})
    hb(f"CELL {name} [rocBLAS-1010 {mode}] tf={tf} err={err} rc={rc} :: {resline}")

cell_complex("complex_fp32", "cgemm", A_c, B_c, np.complex64)
cell_complex("complex_fp64", "zgemm", A_c, B_c, np.complex128)

r = run("rocm-smi --showclocks --showpower 2>/dev/null | grep -E 'sclk|Average Graphics' | head -6")
hb("clocks at end: " + " | ".join(r.stdout.strip().splitlines()))
json.dump(cells, open(OUT + "/cells_job06.json", "w"), indent=1)
activity("5700 XT native session complete", "done")
hb(f"cells_job06.json written ({len(cells)} entries); JOB6 DONE")
