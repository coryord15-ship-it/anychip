#!/usr/bin/env python3
import os, sys
os.environ['ROCR_VISIBLE_DEVICES'] = '2'
os.environ.pop('HIP_VISIBLE_DEVICES', None)
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 9: EMUL iGPU legs (#1875 #1876 #1939), device-isolated.
The combined emul_gpu2 job died at the iGPU probe (hard crash on cuda:2
access with all devices visible). Here only the iGPU is visible."""
import time, json
import torch
print('devices:', torch.cuda.device_count(), flush=True)
name = torch.cuda.get_device_name(0) if torch.cuda.device_count() else 'NONE'
print('device0:', name, flush=True)
RES = {}
def out(n, **kw):
    RES[str(n)] = kw
    print(f'RESULT {n} ' + json.dumps(kw, default=float)[:400], flush=True)
if torch.cuda.device_count():
    dev = 'cuda:0'
    def bench(fn, reps=20):
        for _ in range(3): fn()
        torch.cuda.synchronize(); s = time.time()
        for _ in range(reps): fn()
        torch.cuda.synchronize(); return (time.time()-s)/reps
    # FP16 GEMM ceiling at 1024^3 (#1876) + emulation error by distribution (#1875)
    a = torch.randn(1024, 1024, device=dev, dtype=torch.float16)
    b = torch.randn(1024, 1024, device=dev, dtype=torch.float16)
    ms = bench(lambda: a @ b)
    tf = 2*1024**3/(ms/1000)/1e12
    out(1876, igpu=name, fp16_gemm_tflops=round(float(tf), 3), ms=round(ms, 3),
        note='iGPU FP16 GEMM ceiling at 1024^3 under device isolation')
    import sys as _s
    _s.path.insert(0, os.path.expanduser('~/fp8-2000-run/harness'))
    from fp8bulk import E4M3FN_B
    import numpy as np
    errs = {}
    for dist, gen in (('normal', lambda s: torch.randn(s, device=dev)),
                      ('wide', lambda s: torch.randn(s, device=dev)*30),
                      ('sparse_outlier', lambda s: torch.where(torch.rand(s, device=dev) < 0.01, torch.randn(s, device=dev)*40, torch.randn(s, device=dev)*0.1))):
        x = gen((1024, 1024)); w = gen((1024, 1024))
        ref = (x.double() @ w.double())
        def emu(t):
            a1 = t.detach().float().cpu().numpy().astype(np.float64)
            s = np.abs(a1).max()/448.0
            _, dq, _ = E4M3FN_B.quantize(np.clip(a1/s, -448, 448))
            return torch.tensor(dq*s, device=dev, dtype=torch.float16)
        got = (emu(x) @ emu(w)).double().cpu()
        errs[dist] = round(float(((got-ref).norm()/ref.norm()).item()), 5)
    out(1875, igpu=name, emu_err_by_dist=errs,
        note='FP8-via-FP16 emulation error on the iGPU by input distribution (fp16 GEMM of e4m3-grid values vs fp64 reference)')
    # tile sweep (#1939)
    res = {}
    for sz in (64, 128, 256, 512, 1024, 2048):
        x = torch.randn(sz, sz, device=dev, dtype=torch.float16)
        y = torch.randn(sz, sz, device=dev, dtype=torch.float16)
        m1 = bench(lambda: x @ y, reps=10)
        res[f's{sz}_ms'] = round(m1, 4)
        res[f's{sz}_tflops'] = round(2*sz**3/(m1/1000)/1e12, 3)
    out(1939, **res, note='iGPU FP16 GEMM efficiency by tile size under device isolation')
json.dump(RES, open(os.path.expanduser('~/fp8-2000-run-out/emul_igpu.json'), 'w'), default=float)
print('DONE', flush=True)
