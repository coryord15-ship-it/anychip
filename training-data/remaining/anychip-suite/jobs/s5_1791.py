#!/usr/bin/env python3
"""Battery session 5 — #1791 leg: FP8-stored vs FP16-stored
weights on the emulated (scalar, FP32-arithmetic) Vulkan lane.
vk_lab5 harness (gemm / gemm16 modes), shaders fp8w/fp16w.
Shapes 1024^3 and 512x1024x2048 (equal MACs, different B share).
Correctness vs a float64 host reference replicating the harness's
deterministic LCG fill. Also carries the #1701 coopmat query
text forward from s5_vklanes.json."""
import base64, json, os, subprocess, sys, time
_VENV = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(_VENV):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)] + sys.argv[1:])
import numpy as np
OUT = os.path.expanduser("~/battery-out")
W = "/tmp/vk1791"
os.makedirs(W, exist_ok=True)
res = {"boundary": {"device": "RX 9070 XT gfx1201 via RADV",
                    "lane": "emulated scalar Vulkan GEMM (C1 harness family)",
                    "date": time.strftime("%Y-%m-%d %H:%M %Z")}}
def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def run(cmd, env=None, timeout=300):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=timeout, env=e, cwd=W)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"

for name, b64 in (("vk_lab5.c", "TRAINING_PAYLOAD payloads/6fac3f50532bf4d9.b64.txt"), ("fp8w.comp", "TRAINING_PAYLOAD payloads/9d6115eff2932b45.b64.txt"),
                  ("fp16w.comp", "TRAINING_PAYLOAD payloads/f7f0f4b4b877d70f.b64.txt")):
    with open(os.path.join(W, name), "wb") as f:
        f.write(base64.b64decode(b64))
rc, out = run("gcc -O2 -o vk_lab5 vk_lab5.c -lvulkan -lm 2>&1 | head; "
              "glslangValidator -V --target-env vulkan1.3 -o fp8w.spv fp8w.comp 2>&1 | head -5; "
              "glslangValidator -V --target-env vulkan1.3 -o fp16w.spv fp16w.comp 2>&1 | head -5; ls -la")
res['build'] = out[-400:]
beat(f"build: {out.strip()[-150:]}")

def lcg_bytes(n, st=12345):
    out = np.empty(n, dtype=np.uint8)
    for i in range(n):
        st = (st * 1664525 + 1013904223) & 0xFFFFFFFF
        out[i] = (st >> 24) & 0x7F
    return out, st
def e4m3_lut():
    lut = np.zeros(256, dtype=np.float64)
    for code in range(256):
        s = -1.0 if code & 0x80 else 1.0
        e = (code >> 3) & 0xF; m = code & 0x7
        if e == 0xF and m == 0x7: lut[code] = np.nan
        elif e == 0: lut[code] = s * (m / 8.0) * 2.0 ** -6
        else: lut[code] = s * (1.0 + m / 8.0) * 2.0 ** (e - 7)
    return lut
LUT = e4m3_lut()
SA, SB = np.float32(0.013), np.float32(0.017)

def reference(M, N, K, b16):
    acodes, st = lcg_bytes(M * K)
    A = (LUT[acodes] * np.float64(SA)).reshape(M, K)
    if not b16:
        bcodes, _ = lcg_bytes(K * N, st)
        B = (LUT[bcodes] * np.float64(SB)).reshape(K, N)
    else:
        bbytes, _ = lcg_bytes(K * N, st)
        v32 = (bbytes.astype(np.float32) / np.float32(127.5)) - np.float32(1.0)
        B = (v32.astype(np.float16).astype(np.float64)
             * np.float64(SB)).reshape(K, N)
    return A @ B

def med_disp(out):
    ds = [float(l.split()[1]) for l in out.splitlines() if l.startswith("DISP")]
    return float(np.median(ds)) if ds else None

res['shapes'] = {}
for (M, N, K) in ((64, 64, 64), (1024, 1024, 1024), (512, 1024, 2048)):
    key = f"{M}x{N}x{K}"
    arms = {}
    for mode, spv, b16, tag in (("gemm", "fp8w.spv", False, "fp8stored"),
                                ("gemm16", "fp16w.spv", True, "fp16stored")):
        dump = f"c_{tag}_{key}.bin"
        rc, out = run(f"./vk_lab5 {mode} {spv} {M} {N} {K} 5 1 {dump}",
                      env={"DEVNAME": "9070"}, timeout=300)
        ms = med_disp(out)
        chk = {}
        if rc == 0 and os.path.exists(os.path.join(W, dump)):
            C = np.fromfile(os.path.join(W, dump), dtype=np.float32).reshape(M, N)
            R = reference(M, N, K, b16)
            nan_c = np.isnan(C); nan_r = np.isnan(R)
            chk['nan_mask_match'] = bool((nan_c == nan_r).all())
            fin = ~nan_r
            chk['n_finite'] = int(fin.sum())
            if fin.sum():
                rel = np.abs(C[fin].astype(np.float64) - R[fin]) / np.maximum(np.abs(R[fin]), 1e-6)
                chk['max_rel_finite'] = float(rel.max())
                chk['pass'] = bool(chk['nan_mask_match'] and rel.max() < 0.02)
            else:
                # LCG data carries ~1/128 NaN codes; at K>=1024 every
                # dot product is NaN-poisoned on both sides, so the
                # mask match is the whole check at this shape (the
                # finite-value check runs at 64^3).
                chk['max_rel_finite'] = None
                chk['pass'] = bool(chk['nan_mask_match'])
        arms[tag] = {'rc': rc, 'median_ms': ms,
                     'tflops': (2.0 * M * N * K / (ms / 1e3) / 1e12) if ms else None,
                     'b_bytes': K * N * (2 if b16 else 1),
                     'check': chk, 'tail': out.strip()[-200:]}
        beat(f"{key} {tag}: ms={ms} check={chk}")
    res['shapes'][key] = arms

prev = json.load(open(os.path.join(OUT, 's5_vklanes.json')))
res['coopmat_9070'] = prev.get('coopmat_9070')
res['coopmat_5700'] = prev.get('coopmat_5700')
with open(os.path.join(OUT, 's5_1791.json'), 'w') as f:
    json.dump(res, f, indent=1)
beat("1791 complete")
