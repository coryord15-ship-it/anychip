#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 9: per-tensor FP8 cast census of Qwen4 UD-Q4_K_M.
Substrate: the served GGUF weights dequantised via gguf-py (the only Qwen4
weights on this box). Per tensor: clamped rel-RMS of e4m3fn and e5m2 casts
(unscaled and block-32), sampled to <= 8M values for large tensors.
Checkpointed per tensor to qwen4_census.jsonl. Cells: 1451 1452 1476 1477
(+ Qwen4 half of the MODEL role map)."""
import time, json
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
import numpy as np
sys.path.insert(0, os.path.expanduser('~/wave4-llama/src/gguf-py'))
try:
    import yaml  # noqa
except ImportError:
    import subprocess as _sp
    _sp.run([sys.executable, '-m', 'pip', 'install', '-q', 'pyyaml'], check=False)
import gguf
import types as _t
_fp8mod = _t.ModuleType('fp8bulk_embed')
exec('"""Vectorised numpy FP8 quantiser mirroring harness/fp8ref.py semantics exactly.\nBuild a magnitude table (values as float64 - all FP8 values are exactly\nrepresentable in float64) and quantise with RNE + fp8ref\'s top-of-range rules."""\nimport numpy as np\n\ndef build_table(ebits, mbits, bias, specials):\n    """Returns (vals float64[K], codes uint8[K]) ascending magnitudes, sign bit 0."""\n    emax_field = (1 << ebits) - 1\n    vals, codes = [], []\n    for c in range(128):\n        e = (c >> mbits) & emax_field\n        m = c & ((1 << mbits) - 1)\n        if e == emax_field:\n            if specials == \'ieee\':\n                continue  # inf/nan not in magnitude table\n            else:\n                if m == (1 << mbits) - 1:\n                    continue  # fn nan\n                v = (1.0 + m / (1 << mbits)) * 2.0 ** (e - bias)\n        elif e == 0:\n            v = (m / (1 << mbits)) * 2.0 ** (1 - bias)\n        else:\n            v = (1.0 + m / (1 << mbits)) * 2.0 ** (e - bias)\n        vals.append(v); codes.append(c)\n    return np.array(vals), np.array(codes, dtype=np.uint8)\n\nclass BulkFP8:\n    def __init__(self, name, ebits, mbits, bias, specials):\n        self.name, self.mbits, self.specials = name, mbits, specials\n        self.vals, self.codes = build_table(ebits, mbits, bias, specials)\n        self.max_finite = self.vals[-1]\n        self.top_step = self.vals[-1] - self.vals[-2]\n        self.top_mid = self.vals[-1] + self.top_step / 2\n        self.top_mantissa = int(self.codes[-1]) & ((1 << mbits) - 1)\n        self.inf_code = ((1 << ebits) - 1) << mbits\n\n    def quantize_mag(self, x):\n        """x: float64 array >= 0. Returns (codes uint8 (sign0), dequant float64, kind uint8)\n        kind: 0 finite, 1 inf (ieee overflow)."""\n        v, c = self.vals, self.codes\n        idx = np.searchsorted(v, x, side=\'left\')\n        idx_c = np.minimum(idx, len(v) - 1)\n        exact = (idx < len(v)) & (v[idx_c] == x)\n        # bracket for non-exact, non-overflow\n        hi_i = np.minimum(idx, len(v) - 1)\n        lo_i = np.maximum(idx - 1, 0)\n        d_lo = x - v[lo_i]\n        d_hi = v[hi_i] - x\n        choose_hi = d_hi < d_lo\n        tie = d_lo == d_hi\n        lo_mantissa = (c[lo_i] & ((1 << self.mbits) - 1))\n        choose_hi = choose_hi | (tie & ((lo_mantissa % 2) == 1))\n        pick = np.where(choose_hi, hi_i, lo_i)\n        codes = c[pick].copy()\n        deq = v[pick].copy()\n        kind = np.zeros(x.shape, dtype=np.uint8)\n        # overflow region: x > max_finite handled by bracket vs top rule\n        over = x > self.max_finite\n        if np.any(over):\n            xo = x[over]\n            sat = xo < self.top_mid\n            tie_top = xo == self.top_mid\n            if self.specials == \'ieee\':\n                # below mid -> max finite; at mid -> max finite if top mantissa even else inf;\n                # above mid -> inf\n                # fp8ref semantics: a top-midpoint tie lands on max finite for BOTH\n                # parities (its \'overflow-tie\' kind still returns the max code);\n                # only strictly-above-midpoint overflows to Inf.\n                is_inf = xo > self.top_mid\n                co = np.where(is_inf, self.inf_code, int(c[-1])).astype(np.uint8)\n                do = np.where(is_inf, np.inf, self.max_finite)\n                ko = is_inf.astype(np.uint8)\n            else:\n                co = np.full(xo.shape, int(c[-1]), dtype=np.uint8)\n                do = np.full(xo.shape, self.max_finite)\n                ko = np.zeros(xo.shape, dtype=np.uint8)\n            codes[over] = co; deq[over] = do; kind[over] = ko\n        codes = np.where(exact, c[idx_c], codes)\n        deq = np.where(exact, v[idx_c], deq)\n        return codes, deq, kind\n\n    def quantize(self, x):\n        """Signed float64 array -> (byte codes uint8, dequant float64, kind uint8)."""\n        sign = (x < 0) | ((x == 0) & np.signbit(x))\n        codes, deq, kind = self.quantize_mag(np.abs(x))\n        codes = np.where(sign, codes | 0x80, codes).astype(np.uint8)\n        deq = np.where(sign, -deq, deq)\n        # negative zero input: fp8ref returns code 0 for x==0 regardless of sign\n        codes = np.where(x == 0, 0, codes)\n        deq = np.where(x == 0, 0.0, deq)\n        return codes, deq, kind\n\nE4M3FN_B = BulkFP8(\'E4M3FN\', 4, 3, 7, \'fn\')\nE4M3STD_B = BulkFP8(\'E4M3-STD\', 4, 3, 7, \'ieee\')\nE5M2_B = BulkFP8(\'E5M2\', 5, 2, 15, \'ieee\')\n', _fp8mod.__dict__)
BulkFP8 = _fp8mod.BulkFP8


E4M3FN_B = BulkFP8('E4M3FN', 4, 3, 7, 'fn')
E5M2_B = BulkFP8('E5M2', 5, 2, 15, 'ieee')

def cast_err(x, tbl):
    xf = np.ascontiguousarray(x, dtype=np.float64).ravel()
    s = np.abs(xf).max()/tbl.max_finite if xf.size else 1.0
    s = s if s > 0 else 1.0
    _, q, _ = tbl.quantize(xf/s)
    q = q*s
    num = float(((xf-q)**2).sum()); den = float((xf**2).sum())
    return (num/max(den, 1e-30))**0.5
def cast_err_b32(x, tbl):
    xf = np.ascontiguousarray(x, dtype=np.float64).ravel()
    n = (xf.size//32)*32
    xb = xf[:n].reshape(-1, 32)
    s = np.abs(xb).max(1, keepdims=True)/tbl.max_finite; s[s == 0] = 1.0
    _, q, _ = tbl.quantize(xb/s)
    q = q*s
    num = float(((xb-q)**2).sum()); den = float((xb**2).sum())
    return (num/max(den, 1e-30))**0.5

PATHS = ['/mnt/nvme-stage/models/llm/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf',
         '/mnt/nvme-stage/models/llm/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf']
OUT = os.path.expanduser('~/fp8-2000-run-out/qwen4_census.jsonl')
done = set()
if os.path.exists(OUT):
    for l in open(OUT):
        try: done.add(json.loads(l)['name'])
        except Exception: pass
hb(f'already done: {len(done)}')
out = open(OUT, 'a')
ntot = 0
for path in PATHS:
    if not os.path.exists(path):
        hb(f'MISSING {path}'); continue
    rdr = gguf.GGUFReader(path)
    names = [t.name for t in rdr.tensors]
    hb(f'{os.path.basename(path)}: {len(names)} tensors')
    for t in rdr.tensors:
        ntot += 1
        if t.name in done: continue
        try:
            arr = gguf.quants.dequantize(t.data, t.tensor_type)
        except Exception as e:
            out.write(json.dumps({'name': t.name, 'err': f'dequant {e}'}) + '\n'); out.flush(); continue
        a = np.asarray(arr, dtype=np.float32)
        if a.size > 8_000_000:
            step = int(np.ceil(a.size/8_000_000))
            a = a.ravel()[::step]
        rec = {'name': t.name, 'shape': list(t.shape), 'type': str(t.tensor_type),
               'e4m3': round(cast_err(a, E4M3FN_B), 5), 'e5m2': round(cast_err(a, E5M2_B), 5),
               'e4m3_b32': round(cast_err_b32(a, E4M3FN_B), 5), 'e5m2_b32': round(cast_err_b32(a, E5M2_B), 5)}
        out.write(json.dumps(rec, default=str) + '\n'); out.flush()
        if ntot % 25 == 0: hb(f'progress {ntot}')
out.close()
hb('DONE')
