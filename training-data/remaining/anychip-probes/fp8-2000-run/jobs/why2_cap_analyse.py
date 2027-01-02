import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""Trimmed replication of cap9_analyse.py INPUT section (load_bin /
pool_all / grade identical), validated on the published prose/code rows.
BulkFP8 module source inlined verbatim from cap9_analyse.py. CPU-only."""
import json, math, struct, time
import numpy as np
import types as _t
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
_fp8mod = _t.ModuleType('fp8bulk_embed')
exec('"""Vectorised numpy FP8 quantiser mirroring harness/fp8ref.py semantics exactly.\nBuild a magnitude table (values as float64 - all FP8 values are exactly\nrepresentable in float64) and quantise with RNE + fp8ref\'s top-of-range rules."""\nimport numpy as np\n\ndef build_table(ebits, mbits, bias, specials):\n    """Returns (vals float64[K], codes uint8[K]) ascending magnitudes, sign bit 0."""\n    emax_field = (1 << ebits) - 1\n    vals, codes = [], []\n    for c in range(128):\n        e = (c >> mbits) & emax_field\n        m = c & ((1 << mbits) - 1)\n        if e == emax_field:\n            if specials == \'ieee\':\n                continue  # inf/nan not in magnitude table\n            else:\n                if m == (1 << mbits) - 1:\n                    continue  # fn nan\n                v = (1.0 + m / (1 << mbits)) * 2.0 ** (e - bias)\n        elif e == 0:\n            v = (m / (1 << mbits)) * 2.0 ** (1 - bias)\n        else:\n            v = (1.0 + m / (1 << mbits)) * 2.0 ** (e - bias)\n        vals.append(v); codes.append(c)\n    return np.array(vals), np.array(codes, dtype=np.uint8)\n\nclass BulkFP8:\n    def __init__(self, name, ebits, mbits, bias, specials):\n        self.name, self.mbits, self.specials = name, mbits, specials\n        self.vals, self.codes = build_table(ebits, mbits, bias, specials)\n        self.max_finite = self.vals[-1]\n        self.top_step = self.vals[-1] - self.vals[-2]\n        self.top_mid = self.vals[-1] + self.top_step / 2\n        self.top_mantissa = int(self.codes[-1]) & ((1 << mbits) - 1)\n        self.inf_code = ((1 << ebits) - 1) << mbits\n\n    def quantize_mag(self, x):\n        """x: float64 array >= 0. Returns (codes uint8 (sign0), dequant float64, kind uint8)\n        kind: 0 finite, 1 inf (ieee overflow)."""\n        v, c = self.vals, self.codes\n        idx = np.searchsorted(v, x, side=\'left\')\n        idx_c = np.minimum(idx, len(v) - 1)\n        exact = (idx < len(v)) & (v[idx_c] == x)\n        # bracket for non-exact, non-overflow\n        hi_i = np.minimum(idx, len(v) - 1)\n        lo_i = np.maximum(idx - 1, 0)\n        d_lo = x - v[lo_i]\n        d_hi = v[hi_i] - x\n        choose_hi = d_hi < d_lo\n        tie = d_lo == d_hi\n        lo_mantissa = (c[lo_i] & ((1 << self.mbits) - 1))\n        choose_hi = choose_hi | (tie & ((lo_mantissa % 2) == 1))\n        pick = np.where(choose_hi, hi_i, lo_i)\n        codes = c[pick].copy()\n        deq = v[pick].copy()\n        kind = np.zeros(x.shape, dtype=np.uint8)\n        # overflow region: x > max_finite handled by bracket vs top rule\n        over = x > self.max_finite\n        if np.any(over):\n            xo = x[over]\n            sat = xo < self.top_mid\n            tie_top = xo == self.top_mid\n            if self.specials == \'ieee\':\n                # below mid -> max finite; at mid -> max finite if top mantissa even else inf;\n                # above mid -> inf\n                # fp8ref semantics: a top-midpoint tie lands on max finite for BOTH\n                # parities (its \'overflow-tie\' kind still returns the max code);\n                # only strictly-above-midpoint overflows to Inf.\n                is_inf = xo > self.top_mid\n                co = np.where(is_inf, self.inf_code, int(c[-1])).astype(np.uint8)\n                do = np.where(is_inf, np.inf, self.max_finite)\n                ko = is_inf.astype(np.uint8)\n            else:\n                co = np.full(xo.shape, int(c[-1]), dtype=np.uint8)\n                do = np.full(xo.shape, self.max_finite)\n                ko = np.zeros(xo.shape, dtype=np.uint8)\n            codes[over] = co; deq[over] = do; kind[over] = ko\n        codes = np.where(exact, c[idx_c], codes)\n        deq = np.where(exact, v[idx_c], deq)\n        return codes, deq, kind\n\n    def quantize(self, x):\n        """Signed float64 array -> (byte codes uint8, dequant float64, kind uint8)."""\n        sign = (x < 0) | ((x == 0) & np.signbit(x))\n        codes, deq, kind = self.quantize_mag(np.abs(x))\n        codes = np.where(sign, codes | 0x80, codes).astype(np.uint8)\n        deq = np.where(sign, -deq, deq)\n        # negative zero input: fp8ref returns code 0 for x==0 regardless of sign\n        codes = np.where(x == 0, 0, codes)\n        deq = np.where(x == 0, 0.0, deq)\n        return codes, deq, kind\n\nE4M3FN_B = BulkFP8(\'E4M3FN\', 4, 3, 7, \'fn\')\nE4M3STD_B = BulkFP8(\'E4M3-STD\', 4, 3, 7, \'ieee\')\nE5M2_B = BulkFP8(\'E5M2\', 5, 2, 15, \'ieee\')\n', _fp8mod.__dict__)
BulkFP8 = _fp8mod.BulkFP8
E4M3FN = BulkFP8('E4M3FN', 4, 3, 7, 'fn')
E5M2 = BulkFP8('E5M2', 5, 2, 15, 'ieee')
D = os.path.expanduser('~/fp8-2000-run-out')

def grade(fmt, x):
    xf = np.asarray(x, dtype=np.float64)
    codes, deq, kind = fmt.quantize(xf)
    finite = kind == 0
    denom = float((xf**2).sum())
    if denom == 0: return 0.0, 0.0
    deqc = np.where(finite, deq, np.sign(xf)*fmt.max_finite)
    relc = math.sqrt(float(((deqc-xf)**2).sum())/denom)
    return relc, float((~finite).mean())

def load_bin(path):
    entries = {}
    with open(path, 'rb') as f:
        n = struct.unpack('<I', f.read(4))[0]
        for _ in range(n):
            nl = struct.unpack('<H', f.read(2))[0]
            name = f.read(nl).decode()
            total, seen = struct.unpack('<Q Q', f.read(16))
            nr = struct.unpack('<I', f.read(4))[0]
            arr = np.frombuffer(f.read(4*nr), dtype=np.float32).copy()
            entries[name] = arr
    return entries

def pool_all(entries, cap=2_000_000, seed=7):
    parts = [a for a in entries.values() if a.size]
    if not parts: return np.zeros(0)
    x = np.concatenate(parts)
    if x.size > cap:
        rng = np.random.default_rng(seed)
        x = x[rng.choice(x.size, cap, replace=False)]
    return x

out = {}
for cls, fn in (('prose', 'act2_qwen4.bin'), ('code', 'act2_qwen4_code.bin'),
                ('mixed', 'cap9_qwen4_mixed.bin'), ('special', 'cap9_qwen4_special.bin'),
                ('repet', 'cap9_qwen4_repet.bin'), ('math', 'cap9_qwen4_math.bin')):
    p = f'{D}/{fn}'
    if not os.path.exists(p):
        out[cls] = 'MISSING'; continue
    ent = load_bin(p)
    x = pool_all(ent)
    e4, ov4 = grade(E4M3FN, x); e5, ov5 = grade(E5M2, x)
    out[cls] = {'e4m3': round(e4, 4), 'e5m2': round(e5, 4), 'ov_e4m3': round(ov4, 5), 'n_tensors': len(ent), 'pooled': int(x.size)}
    hb(f'{cls}: {out[cls]}')
    del ent, x

tp = f'{D}/cap9_qwen4_special.toks.json'
if os.path.exists(tp):
    toks = json.load(open(tp))
    specials = [t for t in toks if t['piece'].startswith('<|')]
    from collections import Counter
    out['special_tok_share'] = {'n': len(toks), 'special_n': len(specials),
                                'share': round(len(specials) / max(len(toks), 1), 3),
                                'kinds': Counter(t['piece'] for t in specials).most_common(8)}
    hb(f'special toks: {out["special_tok_share"]}')
with open(f'{D}/why2_cap.json', 'w') as fh: json.dump(out, fh, indent=1)
hb('WROTE why2_cap.json')
print('DONE')
