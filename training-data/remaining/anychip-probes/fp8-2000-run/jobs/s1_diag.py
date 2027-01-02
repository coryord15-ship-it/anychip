#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""S1 diagnostic (self-contained): characterise CPU-vs-GPU block-path
mismatches (e2m5, block32) on the lm_head subsample the cross-check used.
Copies of the table builder / CPU quantiser / GPU quantiser / safetensors
reader from s1_splits.py (which copied s0_anchor.py semantics)."""
import os, sys, json, struct, glob
os.environ.setdefault('ROCR_VISIBLE_DEVICES', '0')
import numpy as np
import torch

def build_table(nbits, ebits, mbits, bias, specials):
    emax_field = (1 << ebits) - 1
    vals, codes = [], []
    for c in range(1 << (nbits - 1)):
        e = (c >> mbits) & emax_field
        m = c & ((1 << mbits) - 1)
        if e == emax_field:
            if specials == 'ieee':
                continue
            if m == (1 << mbits) - 1:
                continue
            v = (1.0 + m / (1 << mbits)) * 2.0 ** (e - bias)
        elif e == 0:
            v = (m / (1 << mbits)) * 2.0 ** (1 - bias)
        else:
            v = (1.0 + m / (1 << mbits)) * 2.0 ** (e - bias)
        vals.append(v); codes.append(c)
    return np.array(vals), np.array(codes, dtype=np.int64)

class FmtCPU:
    def __init__(self, name, nbits, ebits, mbits, bias, specials):
        self.name, self.mbits, self.specials, self.nbits = name, mbits, specials, nbits
        self.vals, self.codes = build_table(nbits, ebits, mbits, bias, specials)
        self.max_finite = self.vals[-1]
        self.top_mid = self.vals[-1] + (self.vals[-1] - self.vals[-2]) / 2
        self.inf_code = ((1 << ebits) - 1) << mbits
    def quantize(self, x):
        ax = np.abs(x.astype(np.float64))
        v, c = self.vals, self.codes
        idx = np.searchsorted(v, ax)
        idxc = np.minimum(idx, len(v) - 1)
        exact = (idx < len(v)) & (v[idxc] == ax)
        hi_i = np.minimum(idx, len(v) - 1); lo_i = np.maximum(idx - 1, 0)
        d_lo = ax - v[lo_i]; d_hi = v[hi_i] - ax
        choose_hi = (d_hi < d_lo) | ((d_lo == d_hi) & (((c[lo_i] & ((1 << self.mbits) - 1)) % 2) == 1))
        pick = np.where(choose_hi, hi_i, lo_i)
        pick = np.where(exact, idxc, pick)
        codes = c[pick].copy(); deq = v[pick].copy()
        over = ax > self.max_finite
        is_inf = np.zeros(ax.shape, dtype=bool)
        if over.any():
            if self.specials == 'ieee':
                is_inf = over & (ax > self.top_mid)
                codes = np.where(is_inf, self.inf_code, codes)
                deq = np.where(is_inf, np.inf, deq)
            else:
                codes = np.where(over, int(c[-1]), codes); deq = np.where(over, self.max_finite, deq)
        sign = x < 0
        codes = np.where(sign, codes + (1 << (self.nbits - 1)), codes)
        deq = np.where(sign, -deq, deq)
        codes = np.where(x == 0, 0, codes); deq = np.where(x == 0, 0.0, deq)
        return codes, deq, is_inf

def read_safetensors(path):
    with open(path, 'rb') as f:
        hlen = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(hlen))
        base = 8 + hlen
        for name, meta in header.items():
            if name == '__metadata__':
                continue
            b0, b1 = meta['data_offsets']
            f.seek(base + b0)
            raw = f.read(b1 - b0)
            dt = meta['dtype']
            if dt == 'BF16':
                u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
                arr = (u << 16).view(np.float32)
            elif dt == 'F16':
                arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
            elif dt == 'F32':
                arr = np.frombuffer(raw, dtype=np.float32)
            else:
                raise ValueError(dt)
            yield name, np.ascontiguousarray(arr, dtype=np.float32)

f = FmtCPU('e2m5', 8, 5, 2, 15, 'ieee')
tab_t = torch.tensor(f.vals, dtype=torch.float32, device='cuda')

def gpu_deq(x):
    tab, max_fin, top_mid, specials, mbits = tab_t, float(f.max_finite), float(f.top_mid), f.specials, f.mbits
    ax = x.abs()
    L = tab.numel()
    idx = torch.searchsorted(tab, ax)
    idxc = idx.clamp(max=L - 1)
    exact = (idx < L) & (tab[idxc] == ax)
    hi_i = idxc; lo_i = (idx - 1).clamp(min=0)
    d_lo = ax - tab[lo_i]; d_hi = tab[hi_i] - ax
    lo_odd = ((lo_i & ((1 << mbits) - 1)) % 2) == 1
    choose_hi = (d_hi < d_lo) | ((d_lo == d_hi) & lo_odd)
    pick = torch.where(choose_hi, hi_i, lo_i)
    pick = torch.where(exact, idxc, pick)
    deq = tab[pick]
    over = ax > max_fin
    is_inf = torch.zeros(ax.shape, dtype=torch.bool, device='cuda')
    if bool(over.any()):
        if specials == 'ieee':
            is_inf = over & (ax > top_mid)
            deq = torch.where(is_inf, torch.tensor(float('inf'), device='cuda'), deq)
        else:
            deq = torch.where(over, torch.tensor(max_fin, device='cuda'), deq)
    deq = torch.where(x < 0, -deq, deq)
    deq = torch.where(x == 0, torch.zeros((), device='cuda'), deq)
    return deq, is_inf

GLIMMER_DIR = '/mnt/nvme-stage/models/glimmer-1.5-hf'
shard = sorted(glob.glob(os.path.join(GLIMMER_DIR, '*.safetensors')))[0]
sample = None
for name, arr in read_safetensors(shard):
    if name == 'lm_head.weight':
        sample = arr.ravel()[:1 << 20].copy()
        break
print('sample', sample.shape, flush=True)

blk = 32
xb = sample.reshape(-1, blk).astype(np.float64)
amax = np.abs(xb).max(axis=1, keepdims=True)
s = np.where(amax > 0, amax / f.max_finite, 1.0)
scaled_c = (xb / s).astype(np.float32)
codes_c, dq_c, inf_c = f.quantize(scaled_c)

x = torch.tensor(sample, device='cuda')
xt = x.reshape(-1, blk)
amax_t = xt.abs().amax(dim=1, keepdim=True)
s_t = torch.where(amax_t > 0, amax_t / float(f.max_finite), torch.ones_like(amax_t))
scaled_g_t = xt / s_t
dq_g_t, inf_g_t = gpu_deq(scaled_g_t)
dq_g = dq_g_t.reshape(-1).cpu().numpy().astype(np.float64)
scaled_g = scaled_g_t.reshape(-1).cpu().numpy().astype(np.float64)
scaled_c_f = scaled_c.astype(np.float64).ravel()
dq_c_f = dq_c.ravel()

mism = dq_c_f != dq_g
idx = np.where(mism)[0]
print('mismatches', idx.size, 'of', sample.size, flush=True)
tab = f.vals
cc = np.searchsorted(tab, np.abs(dq_c_f[idx])); cg = np.searchsorted(tab, np.abs(dq_g[idx]))
print('code-step diffs: max', int(np.abs(cc - cg).max()), 'mean', float(np.abs(cc - cg).mean()), flush=True)
rel = np.abs(scaled_c_f[idx] - scaled_g[idx]) / np.maximum(np.abs(scaled_g[idx]), 1e-30)
print('scaled-input rel diff at mismatches: max', float(rel.max()), 'median', float(np.median(rel)), flush=True)
is_amax = (np.abs(sample.ravel()[idx]) == np.abs(sample.reshape(-1, blk)).max(axis=1)[idx // blk])
print('share of mismatches that are their block amax element:', float(is_amax.mean()), flush=True)
mids = (tab[:-1] + tab[1:]) / 2
def dist_to_mid(v):
    a = np.abs(v)
    j = np.searchsorted(mids, a)
    d = np.where(j < len(mids), np.abs(a - mids[np.minimum(j, len(mids) - 1)]), np.inf)
    d = np.minimum(d, np.where(j > 0, np.abs(a - mids[np.maximum(j - 1, 0)]), np.inf))
    return d
print('dist-to-midpoint at mismatches: median', float(np.median(dist_to_mid(scaled_g[idx]))),
      'vs overall median', float(np.median(dist_to_mid(scaled_g[:200000]))), flush=True)
print('DIAG DONE', flush=True)
