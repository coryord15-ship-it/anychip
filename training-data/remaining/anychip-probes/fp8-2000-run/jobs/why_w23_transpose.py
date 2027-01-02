#!/usr/bin/env python3
"""WHY phase W23 — torch fp8 transpose at 6 GB/s (#526): which kernel serves
1-byte transposes, and does the wall hit other dtypes?
Prelude: re-exec into the torch 2.11 venv (campaign-sanctioned form)."""
import os, sys
VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(VENV, [VENV] + sys.argv)

import json, time
import torch

OUT = os.path.expanduser('~/fp8-2000-run-out/why_w23_results.json')
os.makedirs(os.path.dirname(OUT), exist_ok=True)
res = {'torch': torch.__version__}
print('torch', torch.__version__, 'device', torch.cuda.get_device_name(0), flush=True)

# --- recon: substrate assets + headers (audit D5 substrate sweep input) ---
for d in ('~/fp8-state', '~/fp8-hammer', '~/fp8-hammer/results'):
    p = os.path.expanduser(d)
    res.setdefault('dirs', {})[d] = sorted(os.listdir(p))[:40] if os.path.isdir(p) else 'MISSING'
for h in ('/opt/rocm/include/hipblaslt/hipblaslt.h', '/opt/rocm/include/hipblaslt/hipblaslt-ext.hpp'):
    res.setdefault('headers', {})[h] = os.path.exists(h)
print('recon', json.dumps({k: res[k] for k in ('dirs', 'headers')})[:600], flush=True)

def bench(fn, reps=25):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    ts.sort()
    return ts[len(ts) // 2]  # median ms

DTYPES = [('fp8_e4m3fn', torch.float8_e4m3fn), ('fp8_e5m2', torch.float8_e5m2),
          ('int8', torch.int8), ('uint8', torch.uint8),
          ('bf16', torch.bfloat16), ('fp16', torch.float16),
          ('fp32', torch.float32), ('int32', torch.int32), ('int64', torch.int64)]
SHAPES = [(4096, 4096), (2048, 4096), (1024, 1024)]
res['sweep'] = {}
for name, dt in DTYPES:
    for (r, c) in SHAPES:
        x = torch.randint(0, 127, (r, c), device='cuda').to(dt) if dt != torch.int64 else \
            torch.randint(0, 127, (r, c), device='cuda', dtype=torch.int64)
        nbytes = x.numel() * x.element_size()
        t_tr = bench(lambda: x.t().contiguous())
        t_cp = bench(lambda: x.clone())
        res['sweep'][f'{name}_{r}x{c}'] = {
            'transpose_ms': t_tr, 'transpose_GBs': 2 * nbytes / (t_tr / 1e3) / 1e9,
            'copy_ms': t_cp, 'copy_GBs': 2 * nbytes / (t_cp / 1e3) / 1e9}
        print('sweep', name, r, c, res['sweep'][f'{name}_{r}x{c}'], flush=True)
        del x

# --- profiler: kernel names serving the transpose, per dtype class ---
from torch.profiler import profile, ProfilerActivity
res['kernels'] = {}
for name, dt in [('fp8_e4m3fn', torch.float8_e4m3fn), ('int8', torch.int8),
                 ('bf16', torch.bfloat16), ('fp32', torch.float32)]:
    x = torch.randint(0, 127, (4096, 4096), device='cuda').to(dt)
    for _ in range(3):
        x.t().contiguous()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(10):
            x.t().contiguous()
        torch.cuda.synchronize()
    evs = [(e.key, e.device_time) for e in prof.key_averages() if e.device_time > 0]
    evs.sort(key=lambda kv: -kv[1])
    res['kernels'][name] = evs[:4]
    print('kernels', name, evs[:4], flush=True)
    del x

# --- alternate dispatch: out.copy_(x.t()) vs x.t().contiguous() for fp8 ---
x = torch.randint(0, 127, (4096, 4096), device='cuda').to(torch.float8_e4m3fn)
out = torch.empty((4096, 4096), device='cuda', dtype=torch.float8_e4m3fn)
res['copy_into'] = {'copy__ms': bench(lambda: out.copy_(x.t())),
                    'contig_ms': bench(lambda: x.t().contiguous())}
print('copy_into', res['copy_into'], flush=True)

json.dump(res, open(OUT, 'w'), indent=1)
print('WROTE', OUT, flush=True)
print('DONE', flush=True)
