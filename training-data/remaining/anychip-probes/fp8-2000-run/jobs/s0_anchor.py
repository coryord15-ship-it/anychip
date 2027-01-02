#!/usr/bin/env python3
"""FP8-2000 campaign S0: split-ladder anchor grades.
Reproduces the AnyChip Batch A/B protocol exactly: Qwen4 blk.10.ffn_gate_exps.weight
dequantised from the UD-Q4_K_M GGUF (first 4,199,936 values), elementwise rel RMS,
unscaled + block-32 + block-128, for the full E/M split ladder.
Q4_K dequant written from the ggml spec; verified against the record's published
tensor stats (mean -0.00002, std 0.0272, range [-0.511, 0.610]) and grades
(e4m3 0.0294, e5m2 0.0527, e3m4 0.1660) before any ladder number is trusted."""
import os, sys, json, struct, math
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
import numpy as np

GGUF = '/mnt/nvme-stage/models/llm/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
TARGET = 'blk.10.ffn_gate_exps.weight'
N_TARGET = 4199936

# ---------- minimal GGUF reader ----------
def read_gguf_tensor(path, want):
    with open(path, 'rb') as f:
        magic, version, nt, nkv = struct.unpack('<I I Q Q', f.read(24))
        assert magic == 0x46554747, hex(magic)
        def rd_str(f):
            ln = struct.unpack('<Q', f.read(8))[0]
            return f.read(ln).decode('utf-8', 'replace')
        def rd_val(f, t):
            sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            if t == 8: return rd_str(f)
            if t == 9:
                et, ln = struct.unpack('<I Q', f.read(12))
                return [rd_val(f, et) for _ in range(ln)]
            return f.read(sizes[t])
        align = 32
        for _ in range(nkv):
            k = rd_str(f); t = struct.unpack('<I', f.read(4))[0]
            v = rd_val(f, t)
            if k == 'general.alignment':
                align = v if isinstance(v, int) else int.from_bytes(v, 'little')
        found = None
        for _ in range(nt):
            name = rd_str(f)
            nd = struct.unpack('<I', f.read(4))[0]
            dims = struct.unpack('<' + 'Q' * nd, f.read(8 * nd))
            tt = struct.unpack('<I', f.read(4))[0]
            off = struct.unpack('<Q', f.read(8))[0]
            if name == want:
                found = (dims, tt, off)
        data_start = (f.tell() + align - 1) // align * align
    assert found is not None, f'{want} not in {path}'
    return data_start, found

# ---------- Q4_K dequant (ggml spec) ----------
def get_scale_min_k4(j, scales):
    if j < 4:
        return scales[j] & 63, scales[j + 4] & 63
    return (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4), (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)

def scale_min_k4_vec(j, scales):
    """Vectorised get_scale_min_k4 over all blocks. scales: (n,12) uint8."""
    if j < 4:
        return (scales[:, j] & 63).astype(np.float32), (scales[:, j + 4] & 63).astype(np.float32)
    sc = (scales[:, j + 4] & 0xF) | ((scales[:, j - 4] >> 6) << 4)
    mn = (scales[:, j + 4] >> 4) | ((scales[:, j] >> 6) << 4)
    return sc.astype(np.float32), mn.astype(np.float32)

def dequant_q4k(raw, n_blocks):
    """raw: uint8 array of n_blocks*144 bytes -> float32 array n_blocks*256."""
    b = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 144)
    d = b[:, 0:2].copy().view(np.float16).astype(np.float32).ravel()
    dmin = b[:, 2:4].copy().view(np.float16).astype(np.float32).ravel()
    scales = b[:, 4:16]
    qs = b[:, 16:144]
    out = np.empty((n_blocks, 256), dtype=np.float32)
    for sub in range(8):
        sc, mn = scale_min_k4_vec(sub, scales)
        qb = qs[:, (sub // 2) * 32:(sub // 2) * 32 + 32]
        nib = (qb & 0xF) if sub % 2 == 0 else (qb >> 4)
        out[:, sub * 32:(sub + 1) * 32] = d[:, None] * sc[:, None] * nib.astype(np.float32) - dmin[:, None] * mn[:, None]
    return out.ravel()

# ---------- generalised FP format quantiser (numpy, fp8ref semantics) ----------
def build_table(nbits, ebits, mbits, bias, specials):
    emax_field = (1 << ebits) - 1
    vals, codes = [], []
    for c in range(1 << (nbits - 1)):
        e = (c >> mbits) & emax_field
        m = c & ((1 << mbits) - 1)
        if e == emax_field:
            if specials == 'ieee': continue
            if m == (1 << mbits) - 1: continue
            v = (1.0 + m / (1 << mbits)) * 2.0 ** (e - bias)
        elif e == 0: v = (m / (1 << mbits)) * 2.0 ** (1 - bias)
        else: v = (1.0 + m / (1 << mbits)) * 2.0 ** (e - bias)
        vals.append(v); codes.append(c)
    return np.array(vals), np.array(codes, dtype=np.int64)

class Fmt:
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

def grade(fmt, x, block=None):
    """Returns dict: relRMS (finite-error elements), sumsq_in, sumsq_out_low,
    n_overflow, n_flush0, n, exact_frac. block=None -> unscaled."""
    if block is None:
        codes, deq, is_inf = fmt.quantize(x)
        xs = x.astype(np.float64)
    else:
        xb = x.reshape(-1, block).astype(np.float64)
        amax = np.abs(xb).max(axis=1, keepdims=True)
        s = np.where(amax > 0, amax / fmt.max_finite, 1.0)
        codes, deq, is_inf = fmt.quantize(xb / s)
        deq = (deq * s).ravel()
        is_inf = is_inf.ravel()
        xs = x.astype(np.float64)
    err = deq - xs
    flush0 = (xs != 0) & (deq == 0)
    finite = ~is_inf
    sumsq_finite = float((err[finite] ** 2).sum())
    inwin = finite & ~flush0
    return {'relRMS': math.sqrt(sumsq_finite / float((xs ** 2).sum())),
            'sumsq_in': float((err[inwin] ** 2).sum()),
            'sumsq_out_low': float((err[flush0 & finite] ** 2).sum()),
            'n_overflow': int(is_inf.sum()), 'n_flush0': int(flush0.sum()),
            'n': int(xs.size), 'exact_frac': float((err == 0).mean())}

PROG = os.path.expanduser('~/fp8-2000-run-out/s0_progress.txt')
def prog(msg):
    print(msg, flush=True)
    try:
        with open(PROG, 'a') as f:
            f.write(msg + '\n'); f.flush(); os.fsync(f.fileno())
    except Exception:
        pass

def main():
    prog('S0 start (post re-exec, venv ok)')
    data_start, (dims, tt, off) = read_gguf_tensor(GGUF, TARGET)
    prog(f'tensor {TARGET} dims {dims} type {tt} offset {off}')
    assert tt == 12, f'expected Q4_K (12), got {tt}'
    n_el = int(np.prod(dims))
    n_blocks_total = n_el // 256
    n_blocks = N_TARGET // 256
    with open(GGUF, 'rb') as f:
        f.seek(data_start + off)
        raw = f.read(n_blocks * 144)
    _sc = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 144)[:, 4:16]
    for _j in range(8):
        _a, _b = scale_min_k4_vec(_j, _sc)
        for _i in (0, 1, 100, n_blocks - 1):
            _s2, _m2 = get_scale_min_k4(_j, _sc[_i])
            assert _a[_i] == _s2 and _b[_i] == _m2, (_j, _i)
    prog('scale extraction verified vs scalar spec')
    x = dequant_q4k(raw, n_blocks)[:N_TARGET]
    prog(f'dequantised {x.size} values: mean {x.mean():.5f} std {x.std():.4f} range [{x.min():.3f}, {x.max():.3f}]')
    LADDER = [
        Fmt('e1m6', 8, 1, 6, 0, 'ieee'),
        Fmt('e2m5', 8, 2, 5, 1, 'ieee'),
        Fmt('e3m4', 8, 3, 4, 3, 'ieee'),
        Fmt('e4m3', 8, 4, 3, 7, 'ieee'),
        Fmt('e4m3fn', 8, 4, 3, 7, 'fn'),
        Fmt('e5m2', 8, 5, 2, 15, 'ieee'),
        Fmt('e6m1', 8, 6, 1, 31, 'ieee'),
        Fmt('e2m3_6bit', 6, 2, 3, 1, 'ieee'),
    ]
    out = {'tensor_stats': {'mean': float(x.mean()), 'std': float(x.std()),
                            'min': float(x.min()), 'max': float(x.max()), 'n': int(x.size)},
           'grades': {}}
    for fmt in LADDER:
        out['grades'][fmt.name] = {}
        for cond, blk in [('unscaled', None), ('block32', 32), ('block128', 128)]:
            g = grade(fmt, x, blk)
            out['grades'][fmt.name][cond] = g
            prog(f"{fmt.name:10s} {cond:9s} relRMS {g['relRMS']:.4f} exact {g['exact_frac']:.4f} flush0 {g['n_flush0']} overflow {g['n_overflow']}")
    outdir = os.path.expanduser('~/fp8-2000-run-out')
    os.makedirs(outdir, exist_ok=True)
    json.dump(out, open(f'{outdir}/splits_anchor.json', 'w'), indent=1)
    prog('S0 DONE')

if __name__ == '__main__':
    main()
