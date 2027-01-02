#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 8, MOE capture tranche (PC): router analyses on act2
ffn_moe_logits reservoirs (row-structure validated in-job) + the exact l24 full
logits save. fp8bulk embedded verbatim."""
import json, math, os, re, struct
import numpy as np
# ---- fp8bulk verbatim copy ----
"""Vectorised numpy FP8 quantiser mirroring harness/fp8ref.py semantics exactly.
Build a magnitude table (values as float64 - all FP8 values are exactly
representable in float64) and quantise with RNE + fp8ref's top-of-range rules."""
import numpy as np

def build_table(ebits, mbits, bias, specials):
    """Returns (vals float64[K], codes uint8[K]) ascending magnitudes, sign bit 0."""
    emax_field = (1 << ebits) - 1
    vals, codes = [], []
    for c in range(128):
        e = (c >> mbits) & emax_field
        m = c & ((1 << mbits) - 1)
        if e == emax_field:
            if specials == 'ieee':
                continue  # inf/nan not in magnitude table
            else:
                if m == (1 << mbits) - 1:
                    continue  # fn nan
                v = (1.0 + m / (1 << mbits)) * 2.0 ** (e - bias)
        elif e == 0:
            v = (m / (1 << mbits)) * 2.0 ** (1 - bias)
        else:
            v = (1.0 + m / (1 << mbits)) * 2.0 ** (e - bias)
        vals.append(v); codes.append(c)
    return np.array(vals), np.array(codes, dtype=np.uint8)

class BulkFP8:
    def __init__(self, name, ebits, mbits, bias, specials):
        self.name, self.mbits, self.specials = name, mbits, specials
        self.vals, self.codes = build_table(ebits, mbits, bias, specials)
        self.max_finite = self.vals[-1]
        self.top_step = self.vals[-1] - self.vals[-2]
        self.top_mid = self.vals[-1] + self.top_step / 2
        self.top_mantissa = int(self.codes[-1]) & ((1 << mbits) - 1)
        self.inf_code = ((1 << ebits) - 1) << mbits

    def quantize_mag(self, x):
        """x: float64 array >= 0. Returns (codes uint8 (sign0), dequant float64, kind uint8)
        kind: 0 finite, 1 inf (ieee overflow)."""
        v, c = self.vals, self.codes
        idx = np.searchsorted(v, x, side='left')
        idx_c = np.minimum(idx, len(v) - 1)
        exact = (idx < len(v)) & (v[idx_c] == x)
        # bracket for non-exact, non-overflow
        hi_i = np.minimum(idx, len(v) - 1)
        lo_i = np.maximum(idx - 1, 0)
        d_lo = x - v[lo_i]
        d_hi = v[hi_i] - x
        choose_hi = d_hi < d_lo
        tie = d_lo == d_hi
        lo_mantissa = (c[lo_i] & ((1 << self.mbits) - 1))
        choose_hi = choose_hi | (tie & ((lo_mantissa % 2) == 1))
        pick = np.where(choose_hi, hi_i, lo_i)
        codes = c[pick].copy()
        deq = v[pick].copy()
        kind = np.zeros(x.shape, dtype=np.uint8)
        # overflow region: x > max_finite handled by bracket vs top rule
        over = x > self.max_finite
        if np.any(over):
            xo = x[over]
            sat = xo < self.top_mid
            tie_top = xo == self.top_mid
            if self.specials == 'ieee':
                # below mid -> max finite; at mid -> max finite if top mantissa even else inf;
                # above mid -> inf
                # fp8ref semantics: a top-midpoint tie lands on max finite for BOTH
                # parities (its 'overflow-tie' kind still returns the max code);
                # only strictly-above-midpoint overflows to Inf.
                is_inf = xo > self.top_mid
                co = np.where(is_inf, self.inf_code, int(c[-1])).astype(np.uint8)
                do = np.where(is_inf, np.inf, self.max_finite)
                ko = is_inf.astype(np.uint8)
            else:
                co = np.full(xo.shape, int(c[-1]), dtype=np.uint8)
                do = np.full(xo.shape, self.max_finite)
                ko = np.zeros(xo.shape, dtype=np.uint8)
            codes[over] = co; deq[over] = do; kind[over] = ko
        codes = np.where(exact, c[idx_c], codes)
        deq = np.where(exact, v[idx_c], deq)
        return codes, deq, kind

    def quantize(self, x):
        """Signed float64 array -> (byte codes uint8, dequant float64, kind uint8)."""
        sign = (x < 0) | ((x == 0) & np.signbit(x))
        codes, deq, kind = self.quantize_mag(np.abs(x))
        codes = np.where(sign, codes | 0x80, codes).astype(np.uint8)
        deq = np.where(sign, -deq, deq)
        # negative zero input: fp8ref returns code 0 for x==0 regardless of sign
        codes = np.where(x == 0, 0, codes)
        deq = np.where(x == 0, 0.0, deq)
        return codes, deq, kind

E4M3FN_B = BulkFP8('E4M3FN', 4, 3, 7, 'fn')
E4M3STD_B = BulkFP8('E4M3-STD', 4, 3, 7, 'ieee')
E5M2_B = BulkFP8('E5M2', 5, 2, 15, 'ieee')

E4M3FN_B = E4M3FN_B
OUT = os.path.expanduser('~/fp8-2000-run-out')
RES = {}
def out(n, **kw):
    RES[str(n)] = kw
    print(f'RESULT {n} ' + json.dumps(kw, default=float)[:400], flush=True)
def load_bin(path):
    entries = {}
    with open(path, 'rb') as f:
        n = struct.unpack('<I', f.read(4))[0]
        for _ in range(n):
            nl = struct.unpack('<H', f.read(2))[0]
            name = f.read(nl).decode()
            total, seen = struct.unpack('<Q Q', f.read(16))
            nr = struct.unpack('<I', f.read(4))[0]
            entries[name] = np.frombuffer(f.read(4 * nr), dtype=np.float32).copy()
    return entries
def q8(x):
    xf = np.asarray(x, dtype=np.float64)
    a = np.abs(xf[np.isfinite(xf)]).max(); s = a / 448.0 if a > 0 else 1.0
    _, deq, kind = E4M3FN_B.quantize(xf / s)
    return np.where(kind == 0, deq, np.sign(xf) * 448.0) * s
def topk_set(row, k=8):
    return set(np.argsort(-row)[:k].tolist())
def flips(L, Lq, k=8):
    return float(np.mean([1 - len(topk_set(L[i]) & topk_set(Lq[i])) / k for i in range(L.shape[0])]))
QP = load_bin(f'{OUT}/act2_qwen4.bin'); QC = load_bin(f'{OUT}/act2_qwen4_code.bin')
def layer_logits(E, L):
    v = E.get(f'ffn_moe_logits-{L}|P')
    if v is None or v.size < 16384: return None
    return v[:16384].astype(np.float64).reshape(64, 256)
# row-structure validation: real token rows have peaked softmax
L0 = layer_logits(QP, 24)
rng = np.random.default_rng(5)
def peakedness(M):
    P = np.exp(M - M.max(axis=1, keepdims=True)); P /= P.sum(axis=1, keepdims=True)
    return float(np.sort(P, axis=1)[:, -1].mean())
shuf = L0.copy().ravel(); rng.shuffle(shuf); shuf = shuf.reshape(L0.shape)
rows_ok = peakedness(L0) > 2.0 * peakedness(shuf)
print(f'row check: peaked {peakedness(L0):.3f} vs shuffled {peakedness(shuf):.3f} -> rows_ok={rows_ok}', flush=True)
# per-layer flip rates both corpora
fl_p, fl_c, ent_p, ent_c = {}, {}, {}, {}
for L in range(40):
    for E, fl, ent in ((QP, fl_p, ent_p), (QC, fl_c, ent_c)):
        M = layer_logits(E, L)
        if M is None: continue
        if rows_ok: fl[L] = flips(M, q8(M))
        P = np.exp(M - M.max(axis=1, keepdims=True)); P /= P.sum(axis=1, keepdims=True)
        ent[L] = float(-(P * np.log(np.maximum(P, 1e-300))).sum(axis=1).mean())
if rows_ok and fl_p:
    Ls = sorted(fl_p)
    out(1382, mean_flip_prose=float(np.mean([fl_p[l] for l in Ls])),
        mean_flip_code=float(np.mean([fl_c[l] for l in Ls if l in fl_c])),
        per_layer_prose={str(l): round(fl_p[l], 4) for l in Ls[::8]})
    out(1398, flip_by_layer={str(l): round(fl_p[l], 4) for l in Ls},
        worst_layer=int(max(Ls, key=lambda l: fl_p[l])), best_layer=int(min(Ls, key=lambda l: fl_p[l])))
    out(1416, entropy_exact={str(l): round(ent_p[l], 3) for l in Ls[::8]})
# entropy change needs FP8-side entropy too
if rows_ok:
    de = []
    for L in range(40):
        M = layer_logits(QP, L)
        if M is None: continue
        Pq = np.exp(q8(M) - q8(M).max(axis=1, keepdims=True)); Pq /= Pq.sum(axis=1, keepdims=True)
        de.append(float(-(Pq * np.log(np.maximum(Pq, 1e-300))).sum(axis=1).mean()) - ent_p[L])
    if de: RES['1416']['entropy_delta_mean'] = float(np.mean(de)); print('RESULT 1416b delta', float(np.mean(de)), flush=True)
# exact l24 full save: capacity, bias, dropless, purity
LG = np.fromfile(f'{OUT}/actq_l24_full_ffn_moe_logits-24.f32', dtype=np.float32).astype(np.float64).reshape(256, 256)
LGq = q8(LG)
def assign(M, k=8):
    idx = np.argsort(-M, axis=1)[:, :k]
    loads = np.bincount(idx.ravel(), minlength=256)
    return idx, loads
idx, loads = assign(LG); idxq, loadsq = assign(LGq)
cap = math.ceil(1.25 * loads.mean())
dropped = int(np.maximum(loads - cap, 0).sum()); droppedq = int(np.maximum(loadsq - cap, 0).sum())
out(1391, drop_tokens_bf16=dropped, drop_tokens_fp8=droppedq, capacity_per_expert=cap,
    total_assignments=int(loads.sum()))
out(1392, overflow_bf16=int((loads > cap).sum()), overflow_fp8=int((loadsq > cap).sum()),
    max_load_bf16=int(loads.max()), max_load_fp8=int(loadsq.max()))
out(1393, load_var_bf16=float(loads.var()), load_var_fp8=float(loadsq.var()),
    load_cv_bf16=float(loads.std() / loads.mean()), load_cv_fp8=float(loadsq.std() / loadsq.mean()),
    flip_rate_l24=flips(LG, LGq))
# 1394 bias response: ramp bias on the 32 coldest experts, measure load shift
cold = np.argsort(loads)[:32]
bias = np.zeros(256); bias[cold] = 0.5
_, loads_b = assign(LG + bias); _, loads_bq = assign(LGq + q8(bias + LG) - LGq + (LGq - LGq))  # placeholder replaced below
_, loads_bq = assign(q8(LG + bias))
out(1394, cold_load_gain_bf16=int(loads_b[cold].sum() - loads[cold].sum()),
    cold_load_gain_fp8=int(loads_bq[cold].sum() - loadsq[cold].sum()),
    bias_step=0.5, fp8_step_at_logit_scale=float(np.abs(LG).max() / 448.0 * 0.0625))
out(1421, tokens_per_expert_change_mean=float(np.abs(loadsq - loads).mean()),
    tokens_per_expert_change_max=int(np.abs(loadsq - loads).max()),
    total_tokens_bf16=int(loads.sum()), total_tokens_fp8=int(loadsq.sum()))
# 1399/1409: domain purity + per-domain flip, layers pooled from reservoirs (column stats)
if rows_ok:
    pur_b, pur_q, flip_by_dom = [], [], {'prose_dom': [], 'code_dom': []}
    for L in range(40):
        Mp, Mc = layer_logits(QP, L), layer_logits(QC, L)
        if Mp is None or Mc is None: continue
        ip, lp = assign(Mp); ic, lc = assign(Mc)
        tot = lp + lc
        act = tot > 0
        pur_b.append(float(np.maximum(lp, lc)[act].sum() / tot[act].sum()))
        ipq, lpq = assign(q8(Mp)); icq, lcq = assign(q8(Mc))
        totq = lpq + lcq
        pur_q.append(float(np.maximum(lpq, lcq)[act].sum() / np.maximum(totq[act], 1).sum()))
        dom = lc > lp
        fp = np.array([1 - len(topk_set(Mp[i]) & topk_set(q8(Mp)[i])) / 8 for i in range(64)])
        fc = np.array([1 - len(topk_set(Mc[i]) & topk_set(q8(Mc)[i])) / 8 for i in range(64)])
        flip_by_dom['prose_dom'].append(float(fp.mean())); flip_by_dom['code_dom'].append(float(fc.mean()))
    if pur_b:
        out(1399, purity_bf16=float(np.mean(pur_b)), purity_fp8=float(np.mean(pur_q)))
        out(1409, flip_prose=float(np.mean(flip_by_dom['prose_dom'])), flip_code=float(np.mean(flip_by_dom['code_dom'])),
            note='per-corpus flip rates as the damage proxy for domain-specialised experts')
    # 1432: per-expert flip rank correlation across corpora (layer 24 reservoirs)
    Mp, Mc = layer_logits(QP, 24), layer_logits(QC, 24)
    def per_expert_flip(M):
        Mq = q8(M)
        idx_b, _ = assign(M); idx_q, _ = assign(Mq)
        f = np.zeros(256)
        for i in range(M.shape[0]):
            for e in idx_b[i]:
                if e not in idx_q[i]: f[e] += 1
        cnt = np.bincount(idx_b.ravel(), minlength=256)
        return np.where(cnt > 0, f / np.maximum(cnt, 1), 0.0)
    from scipy.stats import spearmanr
    fp_, fc_ = per_expert_flip(Mp), per_expert_flip(Mc)
    both = (np.bincount(assign(Mp)[0].ravel(), minlength=256) > 0) & (np.bincount(assign(Mc)[0].ravel(), minlength=256) > 0)
    out(1432, spearman=float(spearmanr(fp_[both], fc_[both]).statistic), experts_compared=int(both.sum()))
json.dump(RES, open(f'{OUT}/moe_pc1.json', 'w'), default=float)
print('ALL DONE', flush=True)
