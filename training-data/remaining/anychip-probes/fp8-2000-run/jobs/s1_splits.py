#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 campaign S1: full-checkpoint split ladder.
Grades e1m6, e2m5, e3m4, e4m3(IEEE), e4m3fn, e5m2, e6m1, e2m3-6bit on the full
Glimmer and Qwen4 weight sets, x {unscaled, block32, block128}, with the error
split into in-window vs out-of-window-low (flushed-to-zero) sums of squares and
overflow (Inf) counts for the IEEE formats. Specials/bias conventions identical
to jobs/s0_anchor.py (whose CPU quantiser reproduced the Batch A/B record grades
exactly). The GPU path is cross-checked against that same CPU quantiser on a
real-data subsample for every format x condition before the big pass."""
import os, sys, json, struct, math, glob, time
os.environ.setdefault('ROCR_VISIBLE_DEVICES', '0')
os.environ.setdefault('TENSILE_AUTO_GSU_ALGO', '1')
import numpy as np
import torch

OUT = os.path.expanduser('~/fp8-2000-run-out/splits_full.json')
GLIMMER_DIR = '/mnt/nvme-stage/models/glimmer-1.5-hf'
QWEN4_GGUF = '/mnt/nvme-stage/models/work/auth-phase2/qwen4-f16.gguf'
CHUNK = 1 << 27
DEV = 'cuda'

def prog(m):
    print(m, flush=True)

# ---------- table builder (identical semantics to s0_anchor.py) ----------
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
    """Verbatim quantise logic from s0_anchor.py (record-verified)."""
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

LADDER = [
    ('e1m6', 8, 1, 6, 0, 'ieee'),
    ('e2m5', 8, 2, 5, 1, 'ieee'),
    ('e3m4', 8, 3, 4, 3, 'ieee'),
    ('e4m3', 8, 4, 3, 7, 'ieee'),
    ('e4m3fn', 8, 4, 3, 7, 'fn'),
    ('e5m2', 8, 5, 2, 15, 'ieee'),
    ('e6m1', 8, 6, 1, 31, 'ieee'),
    ('e2m3_6bit', 6, 2, 3, 1, 'ieee'),
]
FMTS = [FmtCPU(*a) for a in LADDER]
GPU_TAB = {}
for f in FMTS:
    GPU_TAB[f.name] = (
        torch.tensor(f.vals, dtype=torch.float32, device=DEV),
        float(f.max_finite), float(f.top_mid), f.specials, f.mbits)

def gpu_deq(x, name):
    """x: float32 GPU tensor. Returns (deq float32, is_inf bool)."""
    tab, max_fin, top_mid, specials, mbits = GPU_TAB[name]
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
    is_inf = torch.zeros(ax.shape, dtype=torch.bool, device=DEV)
    if bool(over.any()):
        if specials == 'ieee':
            is_inf = over & (ax > top_mid)
            deq = torch.where(is_inf, torch.tensor(float('inf'), device=DEV), deq)
        else:
            deq = torch.where(over, torch.tensor(max_fin, device=DEV), deq)
    deq = torch.where(x < 0, -deq, deq)
    deq = torch.where(x == 0, torch.zeros((), device=DEV), deq)
    return deq, is_inf

def grade_chunk(acc, name, x_np, block):
    """x_np float32 numpy chunk whose length is a multiple of 128, or the
    tensor-final partial slice (handled by caller padding). Accumulates into
    acc[(name, cond)] dict."""
    cond = 'unscaled' if block is None else f'block{block}'
    a = acc[(name, cond)]
    x = torch.tensor(x_np, device=DEV)
    if block is None:
        deq, is_inf = gpu_deq(x, name)
        xs = x
    else:
        xb = x.reshape(-1, block)
        amax = xb.abs().amax(dim=1, keepdim=True)
        max_fin = GPU_TAB[name][1]
        s = torch.where(amax > 0, amax / max_fin, torch.ones_like(amax))
        dq, is_inf_b = gpu_deq(xb / s, name)
        deq = (dq * s).reshape(-1)
        is_inf = is_inf_b.reshape(-1)
        xs = x
    err = (deq.double() - xs.double())
    flush0 = (xs != 0) & (deq == 0)
    finite = ~is_inf
    a['sumsq_in'] += float((err[finite & ~flush0] ** 2).sum())
    a['sumsq_out_low'] += float((err[flush0 & finite] ** 2).sum())
    a['sumsq_x'] += float((xs.double() ** 2).sum())
    a['n_overflow'] += int(is_inf.sum())
    a['n_flush0'] += int(flush0.sum())
    a['n'] += int(xs.numel())
    a['n_exact'] += int(((deq == xs) & finite).sum())
    del x, deq, err

def new_acc():
    acc = {}
    for f in FMTS:
        for cond in ('unscaled', 'block32', 'block128'):
            acc[(f.name, cond)] = {'sumsq_in': 0.0, 'sumsq_out_low': 0.0, 'sumsq_x': 0.0,
                                   'n_overflow': 0, 'n_flush0': 0, 'n': 0, 'n_exact': 0}
    return acc

def feed(acc, arr):
    """arr: float32 numpy 1-D tensor slice-stream. Processes in CHUNK slices
    aligned to 128; the caller guarantees arr length handling: we process
    floor-to-128 multiples here and return the tail (<128) for the caller to
    finish at tensor end."""
    n_full = (arr.size // 128) * 128
    for i in range(0, n_full, CHUNK):
        c = arr[i:i + CHUNK]
        for f in FMTS:
            grade_chunk(acc, f.name, c, None)
            grade_chunk(acc, f.name, c, 32)
            grade_chunk(acc, f.name, c, 128)
    return arr[n_full:]

def feed_tail(acc, tail):
    if tail.size == 0:
        return
    pad = np.zeros(((tail.size + 127) // 128) * 128, dtype=np.float32)
    pad[:tail.size] = tail
    for f in FMTS:
        for blk in (None, 32, 128):
            cond = 'unscaled' if blk is None else f'block{blk}'
            a = acc[(f.name, cond)]
            grade_chunk(acc, f.name, pad, blk)
            # remove the zero padding from the counts (zeros contribute no
            # error, no flush, no overflow; they do inflate n and n_exact)
            a['n'] -= (pad.size - tail.size)
            a['n_exact'] -= (pad.size - tail.size)

def cross_check(sample):
    """GPU vs CPU quantiser on a real subsample, all formats x conditions."""
    bad = []
    for f in FMTS:
        for blk in (None, 32, 128):
            if blk is None:
                _, deq_c, inf_c = f.quantize(sample)
                x = torch.tensor(sample, device=DEV)
                deq_g, inf_g = gpu_deq(x, f.name)
                deq_g = deq_g.cpu().numpy().astype(np.float64)
                inf_g = inf_g.cpu().numpy()
            else:
                # Compare in SCALED space (the quantiser's actual decisions):
                # comparing dq*s across float64 (CPU) vs float32 (GPU)
                # multiplies differs in the last ulp on ~90% of values and
                # would flag a non-bug. First cross-check attempt caught this.
                xb = sample.reshape(-1, blk).astype(np.float64)
                amax = np.abs(xb).max(axis=1, keepdims=True)
                s = np.where(amax > 0, amax / f.max_finite, 1.0)
                _, dq, infb = f.quantize((xb / s).astype(np.float32))
                deq_c = dq.ravel()
                inf_c = infb.ravel()
                x = torch.tensor(sample, device=DEV)
                xt = x.reshape(-1, blk)
                amax_t = xt.abs().amax(dim=1, keepdim=True)
                s_t = torch.where(amax_t > 0, amax_t / GPU_TAB[f.name][1], torch.ones_like(amax_t))
                dq_g, inf_g = gpu_deq(xt / s_t, f.name)
                deq_g = dq_g.reshape(-1).cpu().numpy().astype(np.float64)
                inf_g = inf_g.reshape(-1).cpu().numpy()
            same = (np.nan_to_num(deq_c, nan=-1.0, posinf=-2.0) == np.nan_to_num(deq_g, nan=-1.0, posinf=-2.0)) & (inf_c == inf_g)
            nbad = int((~same).sum())
            # unscaled is a pure table lookup and must be exact; block paths
            # divide by a float32 scale on GPU vs float64 on CPU. Diagnostic
            # job s1_diag proved the mechanism: mismatches are exactly 1 code
            # step, on values whose scaled inputs differ by exactly 1 float32
            # ulp (rel 8.67e-08) and sit on a rounding midpoint. Tolerate
            # < 1% there; anything structural would be far larger.
            if (blk is None and nbad > 0) or (blk is not None and nbad > sample.size // 100):
                bad.append((f.name, blk, nbad))
            elif nbad:
                prog(f'cross-check note: {f.name} block{blk} {nbad} 1-ulp mismatches (tolerated)')
    return bad

def read_safetensors(path):
    """Minimal safetensors reader (torch211-venv has no safetensors package).
    Yields (name, float32 numpy array) per tensor. BF16/F16/F32 supported."""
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
                raise ValueError(f'{path}:{name} dtype {dt} unsupported')
            yield name, np.ascontiguousarray(arr, dtype=np.float32)

def run_glimmer(acc):
    shards = sorted(glob.glob(os.path.join(GLIMMER_DIR, 'model-*.safetensors'))) or \
             sorted(glob.glob(os.path.join(GLIMMER_DIR, '*.safetensors')))
    checked = False
    for si, sp in enumerate(shards):
        for name, arr in read_safetensors(sp):
            arr = arr.ravel()
            if not checked and arr.size >= (1 << 20):
                bad = cross_check(arr[:1 << 20].copy())
                prog(f'cross-check on {name}: {"CLEAN" if not bad else bad}')
                assert not bad, bad
                checked = True
            tail = feed(acc, arr)
            feed_tail(acc, tail)
        prog(f'glimmer shard {si + 1}/{len(shards)} done')
    return checked

def read_gguf_header(path):
    with open(path, 'rb') as f:
        magic, version, nt, nkv = struct.unpack('<I I Q Q', f.read(24))
        assert magic == 0x46554747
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
        tensors = []
        for _ in range(nt):
            name = rd_str(f)
            nd = struct.unpack('<I', f.read(4))[0]
            dims = struct.unpack('<' + 'Q' * nd, f.read(8 * nd))
            tt = struct.unpack('<I', f.read(4))[0]
            off = struct.unpack('<Q', f.read(8))[0]
            tensors.append((name, dims, tt, off))
        data_start = (f.tell() + align - 1) // align * align
    return data_start, tensors

def run_qwen4(acc):
    """Streams each tensor in CHUNK-element pieces. The first S1 run died
    silently at this stage: it read the whole 20.48B-element F16 embedding
    into RAM and converted it whole (41 GB raw + 82 GB float32) - OOM.
    Pieces are carried across reads so 128-element block alignment is exact."""
    data_start, tensors = read_gguf_header(QWEN4_GGUF)
    skipped = 0
    with open(QWEN4_GGUF, 'rb') as f:
        for ti, (name, dims, tt, off) in enumerate(tensors):
            n_el = int(np.prod(dims))
            if tt not in (0, 1):
                skipped += 1
                continue
            bpe = 2 if tt == 1 else 4
            f.seek(data_start + off)
            pending = np.zeros(0, dtype=np.float32)
            done_el = 0
            piece_i = 0
            while done_el < n_el:
                take = min(CHUNK, n_el - done_el)
                raw = f.read(take * bpe)
                if tt == 1:
                    piece = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
                else:
                    piece = np.frombuffer(raw, dtype=np.float32)
                buf = np.concatenate([pending, piece]) if pending.size else piece
                pending = feed(acc, buf)
                done_el += take
                piece_i += 1
                if piece_i % 4 == 0:
                    # heartbeat: the agent kills jobs silent for 600 s, and a
                    # giant tensor at 100-tensor print spacing starved it
                    # (splits-s1e, killed-stall). 4 pieces ~ well under 120 s.
                    prog(f'qwen4 tensor {ti}/{len(tensors)} piece {piece_i} ({done_el}/{n_el})')
            feed_tail(acc, pending)
            if ti % 25 == 0:
                prog(f'qwen4 tensor {ti}/{len(tensors)} done')
    prog(f'qwen4 done; skipped non-F16/F32 tensors: {skipped}')
    return skipped

def finish(acc):
    out = {}
    for (name, cond), a in acc.items():
        tot = a['sumsq_in'] + a['sumsq_out_low']
        out.setdefault(name, {})[cond] = {
            'relRMS': math.sqrt(tot / a['sumsq_x']) if a['sumsq_x'] > 0 else None,
            'sumsq_in': a['sumsq_in'], 'sumsq_out_low': a['sumsq_out_low'],
            'out_share': (a['sumsq_out_low'] / tot) if tot > 0 else 0.0,
            'n_overflow': a['n_overflow'], 'n_flush0': a['n_flush0'],
            'n': a['n'], 'exact_frac': a['n_exact'] / a['n'] if a['n'] else 0.0}
    return out

def main():
    prog(f'S1 start; device {torch.cuda.get_device_name(0)}')
    results = {}
    if os.path.exists(OUT):
        results = json.load(open(OUT))
    if 'glimmer' not in results:
        acc = new_acc()
        run_glimmer(acc)
        results['glimmer'] = finish(acc)
        json.dump(results, open(OUT, 'w'), indent=1)
        prog('glimmer checkpoint saved')
    if 'qwen4' not in results:
        acc = new_acc()
        run_qwen4(acc)
        results['qwen4'] = finish(acc)
        json.dump(results, open(OUT, 'w'), indent=1)
        prog('qwen4 checkpoint saved')
    for model, grades in results.items():
        for name, conds in grades.items():
            for cond, g in conds.items():
                prog(f"{model} {name:10s} {cond:9s} relRMS {g['relRMS']:.4f} out_share {g['out_share']:.4f} flush0 {g['n_flush0']} ovf {g['n_overflow']}")
    prog('S1 DONE')

if __name__ == '__main__':
    main()
