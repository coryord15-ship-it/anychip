#!/usr/bin/env python3
"""Battery session 5 — #1487 + #1709: per-tensor ggml mul_mat of
the FP8 GGUF's REAL weight tensors on ROCm0 / Vulkan0 / CPU vs an
FP64 reference (exact dequant), plus torch._scaled_mm on the same
tensors as the raw-library comparison. M=32 seeded inputs."""
import base64, json, os, subprocess, sys, time
_VENV = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(_VENV):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)] + sys.argv[1:])
import numpy as np
OUT = os.path.expanduser("~/battery-out")
S5 = os.path.join(OUT, "s5")
MM = os.path.join(S5, "mm")
os.makedirs(MM, exist_ok=True)
SRC = os.path.expanduser("~/wave4-llama/src")
BUILD = os.path.join(SRC, "build-s5")
GGUF = os.path.join(S5, "fp8_test.gguf")
res = {"boundary": {"vehicle": "ggml_mm_test harness on build-s5 libs; real fp8_test.gguf tensors",
                    "date": time.strftime("%Y-%m-%d %H:%M %Z")}}
def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def run(cmd, timeout=600, cwd=None):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=timeout, cwd=cwd)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"

sys.path.insert(0, os.path.join(SRC, "gguf-py"))
import gguf
reader = gguf.GGUFReader(GGUF)
M = 32
rng = np.random.default_rng(777)
cases = []
for t in reader.tensors:
    if int(t.tensor_type) != int(gguf.GGMLQuantizationType.F8_E4M3):
        continue
    # gguf tensor ne: t.shape is numpy-style reversed (rows, cols)
    n_out, n_in = int(t.shape[0]), int(t.shape[1])
    codes = np.array(t.data, dtype=np.uint8).reshape(n_out, n_in)
    cname = t.name.replace('.', '_')
    cf = os.path.join(MM, cname + ".codes")
    codes.tofile(cf)
    X = (rng.standard_normal((M, n_in)) * 0.5).astype(np.float32)
    xf = os.path.join(MM, cname + ".x")
    X.tofile(xf)
    cases.append({'name': t.name, 'cname': cname, 'K': n_in, 'N': n_out,
                  'codes_file': cf, 'x_file': xf})
    beat(f"case {t.name} K={n_in} N={n_out}")
res['n_cases'] = len(cases)

with open(os.path.join(MM, 'harness.cpp'), 'wb') as f:
    f.write(base64.b64decode("TRAINING_PAYLOAD payloads/7e254b0c2575388d.b64.txt"))
rc, out = run(f"find {BUILD} -name 'libggml*.so' | head -12")
res['libs'] = out[-500:]
libdirs = sorted(set(os.path.dirname(l) for l in out.splitlines() if l.endswith('.so')))
L = " ".join(f"-L{d}" for d in libdirs)
R = ":".join(libdirs)
rc, out = run(f"g++ -O2 -std=c++17 -o {MM}/ggml_mm_test {MM}/harness.cpp "
              f"-I{SRC}/ggml/include -I{SRC}/ggml/src {L} "
              f"-lggml -lggml-base -lggml-cpu -lggml-vulkan -lggml-hip "
              f"-Wl,-rpath,{R} > {MM}/build.log 2>&1; echo rc=$?; tail -6 {MM}/build.log")
res['harness_build'] = out[-600:]
beat(f"harness build: {out.strip()[-160:]}")

def e4m3_decode(codes):
    import torch
    return torch.from_numpy(codes.copy()).view(torch.float8_e4m3fn).float().numpy().astype(np.float64)

results = {}
if 'rc=0' in out:
    for dev in ("ROCm0", "Vulkan0", "CPU"):
        man = os.path.join(MM, f"manifest_{dev}.txt")
        with open(man, 'w') as f:
            for c in cases:
                of = os.path.join(MM, f"{c['cname']}.{dev}.out")
                f.write(f"{c['cname']} {c['K']} {c['N']} {M} {c['codes_file']} {c['x_file']} {of}\n")
        rc, out = run(f"{MM}/ggml_mm_test {dev} {man}", timeout=900)
        beat(f"harness {dev}: rc={rc} {out.strip()[-120:]}")
        results[dev] = {'rc': rc, 'tail': out[-400:]}
    # errors
    import torch
    per = {}
    for c in cases:
        codes = np.fromfile(c['codes_file'], dtype=np.uint8).reshape(c['N'], c['K'])
        X = np.fromfile(c['x_file'], dtype=np.float32).reshape(M, c['K'])
        W64 = e4m3_decode(codes)
        ref = X.astype(np.float64) @ W64.T
        row = {'K': c['K'], 'N': c['N']}
        for dev in ("ROCm0", "Vulkan0", "CPU"):
            of = os.path.join(MM, f"{c['cname']}.{dev}.out")
            if os.path.exists(of):
                got = np.fromfile(of, dtype=np.float32).reshape(M, c['N']).astype(np.float64)
                err = np.abs(got - ref)
                row[dev] = {'max_abs': float(err.max()),
                            'rel_l2': float(np.linalg.norm(got - ref) / np.linalg.norm(ref))}
        # torch _scaled_mm (raw library FP8 GEMM)
        try:
            xq = torch.from_numpy(X).cuda().to(torch.float8_e4m3fn)
            wq = torch.from_numpy(codes.copy()).view(torch.float8_e4m3fn).cuda()
            s = torch.tensor(1.0, device='cuda')
            y = torch._scaled_mm(xq, wq.t(), scale_a=s, scale_b=s, out_dtype=torch.float32)
            got = y.cpu().numpy().astype(np.float64)
            err = np.abs(got - ref)
            row['torch_scaled_mm'] = {'max_abs': float(err.max()),
                                      'rel_l2': float(np.linalg.norm(got - ref) / np.linalg.norm(ref))}
        except Exception as ex:
            row['torch_scaled_mm'] = {'wall': f'{type(ex).__name__}: {str(ex)[:200]}'}
        per[c['name']] = row
        beat(f"errors {c['name']}: " + " ".join(
            f"{d}={row.get(d, {}).get('max_abs')}" for d in ('ROCm0', 'Vulkan0', 'CPU')))
    res['per_tensor'] = per
    for dev in ("ROCm0", "Vulkan0", "CPU", "torch_scaled_mm"):
        vals = [(nm, r[dev]['max_abs']) for nm, r in per.items() if dev in r and 'max_abs' in r[dev]]
        if vals:
            worst = max(vals, key=lambda t: t[1])
            res[f'worst_{dev}'] = {'tensor': worst[0], 'max_abs': worst[1]}
    res['harness_runs'] = results
with open(os.path.join(OUT, 's5_mm.json'), 'w') as f:
    json.dump(res, f, indent=1)
beat("mm complete")
