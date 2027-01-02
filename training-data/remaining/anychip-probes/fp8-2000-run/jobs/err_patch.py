#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""Session-7 ERR patch cells: #785 with the Triton scale fix applied, and
#850 with granularity-matched mean error. Prints RESULT lines only."""
import glob, json, struct
import numpy as np
import torch
import triton
import triton.language as tl
dev = 'cuda'; E4 = torch.float8_e4m3fn; E5 = torch.float8_e5m2
rng = np.random.default_rng(7850)

@triton.jit
def _g(A, B, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    grid_n = tl.cdiv(N, BN)
    pid_m = pid // grid_n; pid_n = pid % grid_n
    rm = pid_m * BM + tl.arange(0, BM); rn = pid_n * BN + tl.arange(0, BN); rk = tl.arange(0, BK)
    a_ptrs = A + rm[:, None] * K + rk[None, :]
    b_ptrs = B + rk[:, None] * N + rn[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        acc += tl.dot(tl.load(a_ptrs), tl.load(b_ptrs))
        a_ptrs += BK; b_ptrs += BK * N
    tl.store(C + rm[:, None] * N + rn[None, :], acc.to(tl.float32))
def triton_mm(a, b):
    M, K = a.shape; Kb, N = b.shape
    c = torch.empty((M, N), device=dev, dtype=torch.float32)
    _g[(triton.cdiv(M, 64) * triton.cdiv(N, 64),)](a, b, c, M, N, K, 64, 64, 64)
    return c

# ---- 785 fixed ----
M = K = N = 256
a32 = torch.tensor(rng.standard_normal((M, K)) * 3, dtype=torch.float32, device=dev)
b32 = torch.tensor(rng.standard_normal((N, K)) * 3, dtype=torch.float32, device=dev)
sa = float(a32.abs().max()) / 400.0; sb = float(b32.abs().max()) / 400.0
a = (a32 / sa).to(E4).contiguous(); b = (b32 / sb).to(E4).contiguous()
ref = (a32.double() @ b32.double().t()).cpu().numpy()
et = (torch._scaled_mm(a, b.t(), scale_a=torch.tensor([sa], device=dev), scale_b=torch.tensor([sb], device=dev),
                       out_dtype=torch.float32).cpu().numpy().astype(np.float64) - ref)
er = triton_mm(a, b.t().contiguous()).cpu().numpy().astype(np.float64) * (sa * sb) - ref
print('RESULT 785 ' + json.dumps({'corr_torch_triton_errors': float(np.corrcoef(et.ravel(), er.ravel())[0, 1]),
                                  'torch_bias': float(et.mean()), 'triton_bias': float(er.mean()),
                                  'torch_meanabs': float(np.abs(et).mean()), 'triton_meanabs': float(np.abs(er).mean())}), flush=True)

# ---- 850 granularity-matched ----
GLIMMER_DIR = '/mnt/nvme-stage/models/glimmer-1.5-hf'
def read_one(path, want):
    with open(path, 'rb') as f:
        hlen = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(hlen)); base = 8 + hlen
        meta = header[want]; b0, b1 = meta['data_offsets']; f.seek(base + b0); raw = f.read(b1 - b0)
        if meta['dtype'] == 'BF16':
            u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32); arr = (u << 16).view(np.float32)
        elif meta['dtype'] == 'F16': arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        else: arr = np.frombuffer(raw, dtype=np.float32)
        return np.ascontiguousarray(arr, dtype=np.float32), tuple(meta['shape'])
def load_t(sub, layer):
    for sp in sorted(glob.glob(os.path.join(GLIMMER_DIR, '*.safetensors'))):
        with open(sp, 'rb') as f:
            hlen = struct.unpack('<Q', f.read(8))[0]; header = json.loads(f.read(hlen))
        for name in header:
            if sub in name and f'layers.{layer}.' in name:
                arr, shape = read_one(sp, name); return arr.reshape(shape)
    raise KeyError(sub)
MATS = []
for layer in (2, 6, 10, 14, 18, 22, 26, 30):
    Wt = torch.tensor(load_t('down_proj', layer), dtype=torch.float32, device=dev)
    d = min(Wt.shape[0], Wt.shape[1], 1024)
    MATS.append(Wt[:d, :d] / np.sqrt(d))
d = MATS[0].shape[0]
xs = torch.tensor(rng.standard_normal((64, d)) * 0.5, dtype=torch.float32, device=dev)
def run_ref(x):
    for Wm in MATS: x = x @ Wm.t()
    return x
def qmm_t(y, Wm, fmt):
    mx = 448.0 if fmt == E4 else 57344.0
    sx = y.abs().max() / mx; sw = Wm.abs().max() / mx
    return torch._scaled_mm((y / sx).to(fmt).contiguous(), (Wm / sw).to(fmt).t(),
                            scale_a=torch.tensor([float(sx)], device=dev), scale_b=torch.tensor([float(sw)], device=dev),
                            out_dtype=torch.float32)
def qmm_r(y, Wm, fmt):
    mx = 448.0 if fmt == E4 else 57344.0
    sx = (y.abs().max(dim=1, keepdim=True).values / mx).clamp(min=1e-12)
    sw = (Wm.abs().max(dim=1, keepdim=True).values / mx).clamp(min=1e-12)
    return (y / sx).to(fmt).float() * sx @ (((Wm / sw).to(fmt).float() * sw).t())
r = run_ref(xs)
res = {}
for tag, fmt, mode in (('e4m3_tensor', E4, 'tensor'), ('e5m2_tensor', E5, 'tensor'), ('e5m2_row', E5, 'row'), ('e4m3_row', E4, 'row')):
    y = xs
    for Wm in MATS: y = qmm_t(y, Wm, fmt) if mode == 'tensor' else qmm_r(y, Wm, fmt)
    res[tag] = {'mean_abs_err': float((y - r).abs().mean()), 'rel_err': float((y - r).norm() / r.norm()),
                'flips': int((y.argmax(dim=1) != r.argmax(dim=1)).sum())}
print('RESULT 850 ' + json.dumps(res), flush=True)
print('err_patch COMPLETE', flush=True)
