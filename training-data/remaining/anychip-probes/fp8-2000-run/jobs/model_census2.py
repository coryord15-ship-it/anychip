#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""MODEL family census v2. The v1 job hand-rolled FP8 value tables in the
wrong units and produced garbage (all errors ~0.9); v1 output is VOID.
v2 embeds the campaign's verified fp8bulk quantiser verbatim."""
import json, os, struct
import numpy as np
import types as _t
_fp8mod = _t.ModuleType('fp8bulk_embed')
exec('"""Vectorised numpy FP8 quantiser mirroring harness/fp8ref.py semantics exactly.\nBuild a magnitude table (values as float64 - all FP8 values are exactly\nrepresentable in float64) and quantise with RNE + fp8ref\'s top-of-range rules."""\nimport numpy as np\n\ndef build_table(ebits, mbits, bias, specials):\n    """Returns (vals float64[K], codes uint8[K]) ascending magnitudes, sign bit 0."""\n    emax_field = (1 << ebits) - 1\n    vals, codes = [], []\n    for c in range(128):\n        e = (c >> mbits) & emax_field\n        m = c & ((1 << mbits) - 1)\n        if e == emax_field:\n            if specials == \'ieee\':\n                continue  # inf/nan not in magnitude table\n            else:\n                if m == (1 << mbits) - 1:\n                    continue  # fn nan\n                v = (1.0 + m / (1 << mbits)) * 2.0 ** (e - bias)\n        elif e == 0:\n            v = (m / (1 << mbits)) * 2.0 ** (1 - bias)\n        else:\n            v = (1.0 + m / (1 << mbits)) * 2.0 ** (e - bias)\n        vals.append(v); codes.append(c)\n    return np.array(vals), np.array(codes, dtype=np.uint8)\n\nclass BulkFP8:\n    def __init__(self, name, ebits, mbits, bias, specials):\n        self.name, self.mbits, self.specials = name, mbits, specials\n        self.vals, self.codes = build_table(ebits, mbits, bias, specials)\n        self.max_finite = self.vals[-1]\n        self.top_step = self.vals[-1] - self.vals[-2]\n        self.top_mid = self.vals[-1] + self.top_step / 2\n        self.top_mantissa = int(self.codes[-1]) & ((1 << mbits) - 1)\n        self.inf_code = ((1 << ebits) - 1) << mbits\n\n    def quantize_mag(self, x):\n        """x: float64 array >= 0. Returns (codes uint8 (sign0), dequant float64, kind uint8)\n        kind: 0 finite, 1 inf (ieee overflow)."""\n        v, c = self.vals, self.codes\n        idx = np.searchsorted(v, x, side=\'left\')\n        idx_c = np.minimum(idx, len(v) - 1)\n        exact = (idx < len(v)) & (v[idx_c] == x)\n        # bracket for non-exact, non-overflow\n        hi_i = np.minimum(idx, len(v) - 1)\n        lo_i = np.maximum(idx - 1, 0)\n        d_lo = x - v[lo_i]\n        d_hi = v[hi_i] - x\n        choose_hi = d_hi < d_lo\n        tie = d_lo == d_hi\n        lo_mantissa = (c[lo_i] & ((1 << self.mbits) - 1))\n        choose_hi = choose_hi | (tie & ((lo_mantissa % 2) == 1))\n        pick = np.where(choose_hi, hi_i, lo_i)\n        codes = c[pick].copy()\n        deq = v[pick].copy()\n        kind = np.zeros(x.shape, dtype=np.uint8)\n        # overflow region: x > max_finite handled by bracket vs top rule\n        over = x > self.max_finite\n        if np.any(over):\n            xo = x[over]\n            sat = xo < self.top_mid\n            tie_top = xo == self.top_mid\n            if self.specials == \'ieee\':\n                # below mid -> max finite; at mid -> max finite if top mantissa even else inf;\n                # above mid -> inf\n                # fp8ref semantics: a top-midpoint tie lands on max finite for BOTH\n                # parities (its \'overflow-tie\' kind still returns the max code);\n                # only strictly-above-midpoint overflows to Inf.\n                is_inf = xo > self.top_mid\n                co = np.where(is_inf, self.inf_code, int(c[-1])).astype(np.uint8)\n                do = np.where(is_inf, np.inf, self.max_finite)\n                ko = is_inf.astype(np.uint8)\n            else:\n                co = np.full(xo.shape, int(c[-1]), dtype=np.uint8)\n                do = np.full(xo.shape, self.max_finite)\n                ko = np.zeros(xo.shape, dtype=np.uint8)\n            codes[over] = co; deq[over] = do; kind[over] = ko\n        codes = np.where(exact, c[idx_c], codes)\n        deq = np.where(exact, v[idx_c], deq)\n        return codes, deq, kind\n\n    def quantize(self, x):\n        """Signed float64 array -> (byte codes uint8, dequant float64, kind uint8)."""\n        sign = (x < 0) | ((x == 0) & np.signbit(x))\n        codes, deq, kind = self.quantize_mag(np.abs(x))\n        codes = np.where(sign, codes | 0x80, codes).astype(np.uint8)\n        deq = np.where(sign, -deq, deq)\n        # negative zero input: fp8ref returns code 0 for x==0 regardless of sign\n        codes = np.where(x == 0, 0, codes)\n        deq = np.where(x == 0, 0.0, deq)\n        return codes, deq, kind\n\nE4M3FN_B = BulkFP8(\'E4M3FN\', 4, 3, 7, \'fn\')\nE4M3STD_B = BulkFP8(\'E4M3-STD\', 4, 3, 7, \'ieee\')\nE5M2_B = BulkFP8(\'E5M2\', 5, 2, 15, \'ieee\')\n', _fp8mod.__dict__)
E4M3FN_B = _fp8mod.E4M3FN_B
E5M2_B = _fp8mod.E5M2_B

MODEL = '/mnt/nvme-stage/models/glimmer-1.5-hf'
OUT = os.path.expanduser('~/fp8-2000-run-out/model_census2.jsonl')
done = set()
if os.path.exists(OUT):
    for line in open(OUT):
        try: done.add(json.loads(line)['name'])
        except Exception: pass
idx = json.load(open(os.path.join(MODEL, 'model.safetensors.index.json')))
shards = {}
for name, shard in idx['weight_map'].items():
    shards.setdefault(shard, []).append(name)
print(f'tensors {len(idx["weight_map"])} already {len(done)}', flush=True)
def cast_err(x, fmt):
    a = float(np.abs(x).max())
    if a == 0: return 0.0
    s = a / fmt.max_finite
    se = sx = 0.0
    flat = x.reshape(-1)
    for i in range(0, flat.size, 8_000_000):
        c = flat[i:i + 8_000_000].astype(np.float64)
        _, dq, kind = fmt.quantize(c / s)
        dq = np.where(kind == 0, dq, np.sign(c) * fmt.max_finite) * s
        se += float(((dq - c) ** 2).sum()); sx += float((c ** 2).sum())
    return float(np.sqrt(se / max(sx, 1e-300)))
def read_tensor(shard, name):
    with open(os.path.join(MODEL, shard), 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        hdr = json.loads(f.read(n))
        info = hdr[name]
        dt = info['dtype']; shape = info['shape']
        off = 8 + n + info['data_offsets'][0]; ln = info['data_offsets'][1] - info['data_offsets'][0]
        f.seek(off); raw = f.read(ln)
    if dt == 'BF16':
        a = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
        return (a << 16).view(np.float32).reshape(shape)
    if dt == 'F16': return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
    if dt == 'F32': return np.frombuffer(raw, dtype=np.float32).reshape(shape)
    raise ValueError(dt)
n_done = 0
with open(OUT, 'a') as ck:
    for shard in sorted(shards):
        for name in shards[shard]:
            if name in done or not name.endswith('weight'): continue
            if 'vision_tower' in name: continue   # MODEL family is the language model; vision census was v1 scope creep
            x = read_tensor(shard, name)
            samp = x.reshape(-1)[::max(1, x.size // 2_000_000)]
            p999 = float(np.quantile(np.abs(samp), 0.999))
            row_err = None
            if x.ndim == 2 and x.shape[0] <= 8192:
                es = [cast_err(x[r:r + 1], E4M3FN_B) for r in range(0, x.shape[0], max(1, x.shape[0] // 64))]
                row_err = float(np.mean(es))
            rec = {'name': name, 'shape': list(x.shape), 'numel': int(x.size),
                   'e4m3': cast_err(x, E4M3FN_B), 'e5m2': cast_err(x, E5M2_B),
                   'amax_over_p999': float(np.abs(x).max() / max(p999, 1e-300)),
                   'row_e4m3_sample': row_err}
            ck.write(json.dumps(rec) + '\n'); ck.flush()
            n_done += 1
            if n_done % 25 == 0: print(f'progress {n_done}', flush=True)
print(f'CENSUS2 DONE new={n_done}', flush=True)
