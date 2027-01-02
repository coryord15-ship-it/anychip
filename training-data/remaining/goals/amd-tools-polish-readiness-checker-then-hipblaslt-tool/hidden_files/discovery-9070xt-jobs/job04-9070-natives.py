#!/usr/bin/env python3
"""Discovery 9070XT - job 4: RX 9070 XT (gfx1201) NATIVE session.
Builds gemm_probe (embedded source) for gfx1201 and measures the
native grid cells at 2048^3 on the real operands: fp16, bf16, fp32,
tf32 (rocBLAS math mode), fp64 (rocBLAS dgemm), int8, fp8 e4m3/e5m2.
Plus the FP8 1024^3 kernel-pick scan (all heuristic algos, NN + TN).
Errors are graded against Cref2048 (CPU FP64 anchor) — never by the
card itself. Saves cells_job04.json."""
import base64, io, json, os, struct, subprocess, sys, tarfile, time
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
os.makedirs(OPS, exist_ok=True)
sys.path.insert(0, OUT + "/kit")
os.chdir(OUT + "/kit")
import format_simulator as fs

src = base64.b64decode("TRAINING_PAYLOAD payloads/67cb3e6d60847a44.b64.txt").decode()
open(OUT + "/gemm_probe.cpp", "w").write(src)
hb("compiling gemm_probe for gfx1201 ...")
r = run(f"/opt/rocm/bin/hipcc -O3 --offload-arch=gfx1201 {OUT}/gemm_probe.cpp "
        f"-o {OUT}/probe1201 -I/opt/rocm/include -L/opt/rocm/lib -lhipblaslt -lhipblas 2>&1 | tail -20")
hb("compile output: " + (r.stdout.strip() or "(clean)"))
if not os.path.exists(OUT + "/probe1201"):
    hb("COMPILE FAILED - stopping this session"); sys.exit(1)

r = run("rocm-smi --showclocks --showpower 2>/dev/null | grep -E 'sclk|Average Graphics' | head -6")
hb("clocks at start: " + " | ".join(r.stdout.strip().splitlines()))

A = np.load(OUT + "/A2048.npy")          # float64 [2048, 2048]
B = np.load(OUT + "/B2048.npy")
CREF = np.load(OUT + "/Cref2048.npy")
M = N = K = 2048
CREF_NORM = float(np.sqrt(np.sum(CREF ** 2)))

def err_of(C):
    return float(np.sqrt(np.sum((C - CREF) ** 2)) / CREF_NORM)

def save(name, arr):
    arr.tofile(f"{OPS}/{name}")
    return f"{OPS}/{name}"

# ---- operand prep ----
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
    """Per-tensor scaled FP8 encoding via the kit's vectorized quantizer
    + an enumerated decode table for byte mapping."""
    layout = {"name": "enc", "exponent": e, "mantissa": m}
    layout.update(semantics)
    maxfin = fs.max_finite(layout)
    s = float(np.max(np.abs(x))) / maxfin
    q = fs._quantize_array(x / s, layout)          # quantized levels (float64)
    # decode table: every byte pattern -> value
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
    # verify nearest-match quality on a sample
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

PROBE = OUT + "/probe1201"
ENV = "LD_LIBRARY_PATH=/opt/rocm/lib "
def probe(args, want_c=True):
    r = run(ENV + PROBE + " " + args)
    out = r.stdout + r.stderr
    tf = None
    for line in out.splitlines():
        if line.startswith("RESULT"):
            for tok in line.split():
                if tok.startswith("tf="):
                    tf = float(tok[3:])
    return out, tf

def read_c(path, dtype):
    raw = np.fromfile(path, dtype=dtype)
    return raw.reshape(N, M).T.astype(np.float64)   # harness C buffer is col-major (M,N)

cells = []
def cell(name, route, args, cfile, cdtype, post=None):
    out, tf = probe(args)
    err = None
    if cfile and os.path.exists(cfile):
        C = read_c(cfile, cdtype)
        if post is not None:
            C = post(C)
        err = err_of(C)
    cells.append({"type": name, "route": route, "tf": tf, "err": err})
    hb(f"CELL {name} [{route}] tf={tf} err={err}")
    for line in out.splitlines():
        if line.startswith(("DEVICE", "USING", "HEURISTIC", "FP8 scale", "TF32")):
            hb("  " + line)
    return out

# ---- native grid cells (stock heuristic pick, algo 0) ----
cell("fp16", "native hipblasLt TN-equiv grid conv", f"--mode grid --dtype fp16 --a {OPS}/A_fp16.bin --b {OPS}/B_fp16.bin --c {OPS}/C_fp16.bin --reps 20", OPS + "/C_fp16.bin", np.float32)
cell("bf16", "native hipblasLt", f"--mode grid --dtype bf16 --a {OPS}/A_bf16.bin --b {OPS}/B_bf16.bin --c {OPS}/C_bf16.bin --reps 20", OPS + "/C_bf16.bin", np.float32)
cell("fp32", "native hipblasLt", f"--mode grid --dtype fp32 --a {OPS}/A_fp32.bin --b {OPS}/B_fp32.bin --c {OPS}/C_fp32.bin --reps 20", OPS + "/C_fp32.bin", np.float32)
cell("tf32", "rocBLAS GemmEx TF32 math mode", f"--mode tf32 --a {OPS}/A_fp32.bin --b {OPS}/B_fp32.bin --c {OPS}/C_tf32.bin --reps 20", OPS + "/C_tf32.bin", np.float32)
cell("fp64", "native rocBLAS dgemm", f"--mode dgemm --a {OPS}/A_fp64.bin --b {OPS}/B_fp64.bin --c {OPS}/C_fp64.bin --reps 10", OPS + "/C_fp64.bin", np.float64)
cell("int8", "native hipblasLt int8 (int32 out, host rescale)",
     f"--mode grid --dtype int8 --a {OPS}/A_int8.bin --b {OPS}/B_int8.bin --c {OPS}/C_int8.bin --reps 20",
     OPS + "/C_int8.bin", np.int32, post=lambda C: C * (sA8 * sB8))
cell("fp8_e4m3", "native hipblasLt fp8 (per-tensor scales)",
     f"--mode grid --dtype fp8e4m3 --a {OPS}/A_fp8e4m3.bin --b {OPS}/B_fp8e4m3.bin --c {OPS}/C_fp8e4m3.bin --reps 20 --ascale {sA43} --bscale {sB43}",
     OPS + "/C_fp8e4m3.bin", np.float32)
cell("fp8_e5m2", "native hipblasLt fp8 (per-tensor scales)",
     f"--mode grid --dtype fp8e5m2 --a {OPS}/A_fp8e5m2.bin --b {OPS}/B_fp8e5m2.bin --c {OPS}/C_fp8e5m2.bin --reps 20 --ascale {sA52} --bscale {sB52}",
     OPS + "/C_fp8e5m2.bin", np.float32)

# ---- algo landscape at the grid shape for fp16 + fp8 ----
for dt, af, bf, extra in (("fp16", "A_fp16.bin", "B_fp16.bin", ""),
                          ("fp8e4m3", "A_fp8e4m3.bin", "B_fp8e4m3.bin", f"--ascale {sA43} --bscale {sB43}")):
    out, _ = probe(f"--mode grid --dtype {dt} --a {OPS}/{af} --b {OPS}/{bf} --c {OPS}/C_tmp.bin --list-algos 1 {extra}")
    hb(f"ALGOS grid-2048 {dt}:")
    for line in out.splitlines():
        if line.startswith(("ALGO", "HEURISTIC")):
            hb("  " + line)

# ---- FP8 1024^3 kernel-pick question (Dec probe was NN, ~49.6 TF) ----
for dt in ("fp8e4m3", "fp8e5m2"):
    for ta, tb in (("N", "N"), ("T", "N"), ("N", "T"), ("T", "T")):
        out, _ = probe(f"--mode scan --dtype {dt} --m 1024 --n 1024 --k 1024 --ta {ta} --tb {tb} --list-algos 1")
        algos = [l for l in out.splitlines() if l.startswith("ALGO")]
        hb(f"SCAN {dt} 1024^3 {ta}{tb}: " + " | ".join(algos[:8]))
out, _ = probe("--mode scan --dtype fp16 --m 1024 --n 1024 --k 1024 --ta N --tb N --list-algos 1")
hb("SCAN fp16 1024^3 NN: " + " | ".join(l for l in out.splitlines() if l.startswith("ALGO"))[:1500])

r = run("rocm-smi --showclocks --showpower 2>/dev/null | grep -E 'sclk|Average Graphics' | head -6")
hb("clocks at end: " + " | ".join(r.stdout.strip().splitlines()))
json.dump(cells, open(OUT + "/cells_job04.json", "w"), indent=1)
hb("cells_job04.json written; JOB4 DONE")
