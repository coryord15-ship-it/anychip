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
    f.write(base64.b64decode("Ly8gZ2dtbF9tbV90ZXN0LmNwcCAtIGJhdHRlcnkgc2Vzc2lvbiA1LCAjMTQ4NyArICMxNzA5IGhhcm5lc3MuCi8vIEZvciBlYWNoIGNhc2UgaW4gYSBtYW5pZmVzdDogbXVsX21hdChXX2Y4ZTRtMyBbSyxOXSwgWF9mMzIgW0ssTV0pCi8vIG9uIG9uZSBnZ21sIGJhY2tlbmQgZGV2aWNlIChhcmd2WzFdID0gZGV2aWNlIG5hbWUsIGUuZy4gVnVsa2FuMCwKLy8gSElQMCwgQ1BVKSwgcmVzdWx0IHdyaXR0ZW4gYXMgRjMyIFtOLE1dIGJpbmFyeS4KLy8gTWFuaWZlc3QgKHRleHQpOiBvbmUgY2FzZSBwZXIgbGluZTogbmFtZSBLIE4gTSBjb2Rlc2ZpbGUgeGZpbGUgb3V0ZmlsZQovLyBjb2Rlc2ZpbGU6IE4qSyB1aW50OCBFNE0zIGNvZGVzLCByb3ctbWFqb3IgW05dW0tdIChnZ3VmIG9yZGVyOgovLyBuZTA9SyBjb250aWd1b3VzKS4geGZpbGU6IE0qSyBmbG9hdDMyLCByb3ctbWFqb3IgW01dW0tdLgovLyBPdXRwdXQ6IE4qTSBmbG9hdDMyIHJvdy1tYWpvciBbTl1bTV0gKGdnbWwgcmVzdWx0IG5lMD1OIGZhc3Rlc3Q7Ci8vIGdnbWwgc3RvcmVzIHJlc3VsdCBhcyBbTl1bTV0gd2l0aCBOIGNvbnRpZ3VvdXMgcGVyIGNvbHVtbiBtIC0tCi8vIHdlIHRyYW5zcG9zZSBvbiB3cml0ZSBzbyB0aGUgZmlsZSBpcyBbTV1bTl0gcm93LW1ham9yOiByb3cgbSA9Ci8vIG91dHB1dCB2ZWN0b3IgZm9yIGlucHV0IHJvdyBtLiBTZWUgcHl0aG9uIHNpZGU6IGl0IHJlYWRzIFtNXVtOXS4pCiNpbmNsdWRlICJnZ21sLmgiCiNpbmNsdWRlICJnZ21sLWJhY2tlbmQuaCIKI2luY2x1ZGUgImdnbWwtYWxsb2MuaCIKI2luY2x1ZGUgImdnbWwtY3B1LmgiCiNpbmNsdWRlIDxjc3RkaW8+CiNpbmNsdWRlIDxjc3RyaW5nPgojaW5jbHVkZSA8Y3N0ZGxpYj4KI2luY2x1ZGUgPHZlY3Rvcj4KI2luY2x1ZGUgPHN0cmluZz4KCnN0YXRpYyBzdGQ6OnZlY3RvcjxjaGFyPiBzbHVycChjb25zdCBjaGFyICogcGF0aCwgc2l6ZV90IGV4cGVjdCkgewogICAgRklMRSAqIGYgPSBmb3BlbihwYXRoLCAicmIiKTsKICAgIGlmICghZikgeyBmcHJpbnRmKHN0ZGVyciwgIm5vIGZpbGUgJXNcbiIsIHBhdGgpOyBleGl0KDIpOyB9CiAgICBzdGQ6OnZlY3RvcjxjaGFyPiBidWYoZXhwZWN0KTsKICAgIGlmIChmcmVhZChidWYuZGF0YSgpLCAxLCBleHBlY3QsIGYpICE9IGV4cGVjdCkgewogICAgICAgIGZwcmludGYoc3RkZXJyLCAic2hvcnQgcmVhZCAlc1xuIiwgcGF0aCk7IGV4aXQoMik7CiAgICB9CiAgICBmY2xvc2UoZik7CiAgICByZXR1cm4gYnVmOwp9CgppbnQgbWFpbihpbnQgYXJnYywgY2hhciAqKiBhcmd2KSB7CiAgICBpZiAoYXJnYyA8IDMpIHsgZnByaW50ZihzdGRlcnIsICJ1c2FnZTogJXMgPGRldmljZT4gPG1hbmlmZXN0PlxuIiwgYXJndlswXSk7IHJldHVybiAyOyB9CiAgICBjb25zdCBjaGFyICogd2FudCA9IGFyZ3ZbMV07CiAgICBnZ21sX2JhY2tlbmRfbG9hZF9hbGwoKTsKICAgIGdnbWxfYmFja2VuZF90IGJhY2tlbmQgPSBudWxscHRyOwogICAgc2l6ZV90IG5kID0gZ2dtbF9iYWNrZW5kX2Rldl9jb3VudCgpOwogICAgZm9yIChzaXplX3QgaSA9IDA7IGkgPCBuZDsgaSsrKSB7CiAgICAgICAgZ2dtbF9iYWNrZW5kX2Rldl90IGQgPSBnZ21sX2JhY2tlbmRfZGV2X2dldChpKTsKICAgICAgICBwcmludGYoIkRFViAlcyAoJXMpXG4iLCBnZ21sX2JhY2tlbmRfZGV2X25hbWUoZCksCiAgICAgICAgICAgICAgIGdnbWxfYmFja2VuZF9kZXZfZGVzY3JpcHRpb24oZCkpOwogICAgICAgIGlmICghc3RyY21wKGdnbWxfYmFja2VuZF9kZXZfbmFtZShkKSwgd2FudCkpCiAgICAgICAgICAgIGJhY2tlbmQgPSBnZ21sX2JhY2tlbmRfZGV2X2luaXQoZCwgbnVsbHB0cik7CiAgICB9CiAgICBpZiAoIWJhY2tlbmQpIHsgZnByaW50ZihzdGRlcnIsICJkZXZpY2UgJXMgbm90IGZvdW5kXG4iLCB3YW50KTsgcmV0dXJuIDI7IH0KCiAgICBGSUxFICogbWYgPSBmb3Blbihhcmd2WzJdLCAiciIpOwogICAgaWYgKCFtZikgeyBmcHJpbnRmKHN0ZGVyciwgIm5vIG1hbmlmZXN0XG4iKTsgcmV0dXJuIDI7IH0KICAgIGNoYXIgbmFtZVsyNTZdLCBjZlsxMDI0XSwgeGZbMTAyNF0sIG9mWzEwMjRdOwogICAgbG9uZyBsb25nIEssIE4sIE07CiAgICB3aGlsZSAoZnNjYW5mKG1mLCAiJTI1NXMgJWxsZCAlbGxkICVsbGQgJTEwMjNzICUxMDIzcyAlMTAyM3MiLAogICAgICAgICAgICAgICAgICBuYW1lLCAmSywgJk4sICZNLCBjZiwgeGYsIG9mKSA9PSA3KSB7CiAgICAgICAgYXV0byBjb2RlcyA9IHNsdXJwKGNmLCAoc2l6ZV90KShOICogSykpOwogICAgICAgIGF1dG8geGRhdGEgPSBzbHVycCh4ZiwgKHNpemVfdCkoTSAqIEsgKiA0KSk7CiAgICAgICAgZ2dtbF9pbml0X3BhcmFtcyBpcCA9IHsgNjR1bGwgKiAxMDI0ICogMTAyNCwgbnVsbHB0ciwgdHJ1ZSB9OwogICAgICAgIGdnbWxfY29udGV4dCAqIGN0eCA9IGdnbWxfaW5pdChpcCk7CiAgICAgICAgZ2dtbF90ZW5zb3IgKiBXID0gZ2dtbF9uZXdfdGVuc29yXzJkKGN0eCwgR0dNTF9UWVBFX0Y4X0U0TTMsIEssIE4pOwogICAgICAgIGdnbWxfdGVuc29yICogWCA9IGdnbWxfbmV3X3RlbnNvcl8yZChjdHgsIEdHTUxfVFlQRV9GMzIsIEssIE0pOwogICAgICAgIC8vIEY4X0U0TTMgaXMgYSBzY2FsZWQgdHlwZSBpbiB0aGlzIHRyZWU6IHBsYWluIGdnbWxfbXVsX21hdAogICAgICAgIC8vIGFib3J0czsgdGhlIHNjYWxlIGdvZXMgdGhyb3VnaCBnZ21sX211bF9tYXRfZXh0LgogICAgICAgIGdnbWxfdGVuc29yICogUyA9IGdnbWxfbmV3X3RlbnNvcl8xZChjdHgsIEdHTUxfVFlQRV9GMzIsIDEpOwogICAgICAgIGdnbWxfdGVuc29yICogUiA9IGdnbWxfbXVsX21hdF9leHQoY3R4LCBXLCBYLCBTLCBudWxscHRyKTsgLy8gW04sIE1dCiAgICAgICAgZ2dtbF9nYWxsb2NyX3QgZ2FsbG9jID0gZ2dtbF9nYWxsb2NyX25ldygKICAgICAgICAgICAgZ2dtbF9iYWNrZW5kX2dldF9kZWZhdWx0X2J1ZmZlcl90eXBlKGJhY2tlbmQpKTsKICAgICAgICBnZ21sX2NncmFwaCAqIGdyYXBoID0gZ2dtbF9uZXdfZ3JhcGgoY3R4KTsKICAgICAgICBnZ21sX2J1aWxkX2ZvcndhcmRfZXhwYW5kKGdyYXBoLCBSKTsKICAgICAgICBpZiAoIWdnbWxfZ2FsbG9jcl9hbGxvY19ncmFwaChnYWxsb2MsIGdyYXBoKSkgewogICAgICAgICAgICBmcHJpbnRmKHN0ZGVyciwgImFsbG9jIGZhaWxlZCAlc1xuIiwgbmFtZSk7IHJldHVybiAzOwogICAgICAgIH0KICAgICAgICBnZ21sX2JhY2tlbmRfdGVuc29yX3NldChXLCBjb2Rlcy5kYXRhKCksIDAsIChzaXplX3QpKE4gKiBLKSk7CiAgICAgICAgZ2dtbF9iYWNrZW5kX3RlbnNvcl9zZXQoWCwgeGRhdGEuZGF0YSgpLCAwLCAoc2l6ZV90KShNICogSyAqIDQpKTsKICAgICAgICBmbG9hdCBvbmUgPSAxLjBmOwogICAgICAgIGdnbWxfYmFja2VuZF90ZW5zb3Jfc2V0KFMsICZvbmUsIDAsIDQpOwogICAgICAgIGlmIChnZ21sX2JhY2tlbmRfZ3JhcGhfY29tcHV0ZShiYWNrZW5kLCBncmFwaCkgIT0gR0dNTF9TVEFUVVNfU1VDQ0VTUykgewogICAgICAgICAgICBmcHJpbnRmKHN0ZGVyciwgImNvbXB1dGUgZmFpbGVkICVzXG4iLCBuYW1lKTsgcmV0dXJuIDM7CiAgICAgICAgfQogICAgICAgIHN0ZDo6dmVjdG9yPGZsb2F0PiBvdXQoKHNpemVfdCkoTiAqIE0pKTsKICAgICAgICBnZ21sX2JhY2tlbmRfdGVuc29yX2dldChSLCBvdXQuZGF0YSgpLCAwLCAoc2l6ZV90KShOICogTSAqIDQpKTsKICAgICAgICAvLyBSIGlzIFtOLCBNXSBjb2x1bW4tbWFqb3IgKG5lMD1OKTogb3V0W20qTiArIG5dLiBXcml0ZSBbTV1bTl0uCiAgICAgICAgRklMRSAqIG8gPSBmb3BlbihvZiwgIndiIik7CiAgICAgICAgZndyaXRlKG91dC5kYXRhKCksIDQsIChzaXplX3QpKE4gKiBNKSwgbyk7CiAgICAgICAgZmNsb3NlKG8pOwogICAgICAgIHByaW50ZigiQ0FTRSAlcyBkb25lXG4iLCBuYW1lKTsKICAgICAgICBnZ21sX2dhbGxvY3JfZnJlZShnYWxsb2MpOwogICAgICAgIGdnbWxfZnJlZShjdHgpOwogICAgfQogICAgZmNsb3NlKG1mKTsKICAgIGdnbWxfYmFja2VuZF9mcmVlKGJhY2tlbmQpOwogICAgcHJpbnRmKCJBTExET05FXG4iKTsKICAgIHJldHVybiAwOwp9Cg=="))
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
