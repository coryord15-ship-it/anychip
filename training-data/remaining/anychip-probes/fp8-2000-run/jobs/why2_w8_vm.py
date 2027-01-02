#!/usr/bin/env python3
"""WHY W8 (VM side): granularity through the storage AND GEMM paths on
the same tensors, error decomposed per stage. Exact (float64)
accumulation isolates the storage contribution inside the GEMM; a
float32-accumulation arm adds the accumulation term. BulkFP8 inlined
from the campaign harness (fp8ref semantics)."""
import json, math, time
import numpy as np
import types as _t
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)

src = open('~/workspace/anychip-probes/fp8-2000-run/jobs/cap9_analyse.py').read()
body = src.split('E4M3FN = BulkFP8')[0].split("exec('", 1)[1].rsplit("', _fp8mod.__dict__)", 1)[0].replace("\\'", "'").replace('\\n', '\n')
_fp8mod = _t.ModuleType('fp8bulk_embed'); exec(body, _fp8mod.__dict__)
E4 = _fp8mod.BulkFP8('E4M3FN', 4, 3, 7, 'fn')

def quant_blocks(x, block):
    """x (..., K) float64 -> dequantised, per-block-along-K e4m3 scales.
    block=None -> per-tensor; block='row' -> per row (whole K); else int."""
    xf = np.asarray(x, dtype=np.float64)
    K = xf.shape[-1]
    if block is None:
        s = np.abs(xf).max() / 448.0
        return E4.quantize(xf / s)[1] * s
    if block == 'row':
        s = np.abs(xf).max(axis=-1, keepdims=True) / 448.0
        return E4.quantize(xf / s)[1] * s
    pad = (-K) % block
    xp = np.pad(xf, [(0, 0)] * (xf.ndim - 1) + [(0, pad)])
    nb = xp.shape[-1] // block
    xr = xp.reshape(*xp.shape[:-1], nb, block)
    s = np.abs(xr).max(axis=-1, keepdims=True) / 448.0
    dq = E4.quantize(xr / s)[1] * s
    return dq.reshape(xp.shape)[..., :K]

def rel(a, b):
    return float(np.sqrt(((a - b) ** 2).sum() / (b ** 2).sum()))

rng = np.random.default_rng(11)
res = {}
for dist in ('gauss', 'heavy'):
    for K in (256, 4096, 16384):
        A = rng.standard_normal((256, K)) * 1.5
        B = rng.standard_normal((K, 256)) * 0.7
        if dist == 'heavy':
            A[3, :64] *= 60.0      # one hot block in one row
            B[:32, 7] *= 40.0      # one hot slice in one column
        ref64 = A @ B
        ref32 = A.astype(np.float32) @ B.astype(np.float32)
        row = {'ref32_accum_err': rel(ref32.astype(np.float64), ref64)}
        for gname, g in (('tensor', None), ('row', 'row'), ('block128', 128), ('block32', 32)):
            Ad = quant_blocks(A, g); Bd = quant_blocks(B.T.copy(), g)  # B blocks along its K axis = rows of B.T
            Bd = Bd.T
            row[f'storA_{gname}'] = round(rel(Ad, A), 5)
            row[f'storB_{gname}'] = round(rel(Bd, B), 5)
            gemm64 = Ad @ Bd
            row[f'gemm64_{gname}'] = round(rel(gemm64, ref64), 5)
            gemm32 = Ad.astype(np.float32) @ Bd.astype(np.float32)
            row[f'gemm32_{gname}'] = round(rel(gemm32.astype(np.float64), ref64), 5)
        res[f'{dist}_K{K}'] = row
        hb(f'{dist} K={K}: {row}')
with open('~/workspace/anychip-probes/fp8-2000-run/why2_w8_vm.json', 'w') as fh:
    json.dump(res, fh, indent=1)
hb('WROTE why2_w8_vm.json')
print('DONE')
