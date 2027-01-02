#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 campaign SCALE lab L3 (session 3): the activation-side tranche deferred
by session 2, now unlocked by the A1 captures. Ideas: 112, 115, 116, 117, 121, 131,
132, 133, 134, 140, 141, 147, 148, 151, 154, 155. (#152/#153 stay QUEUED: the A1
reservoirs aggregate prefill+decode and destroy token order - they need a
split/time-ordered capture, stated in CAMPAIGN-LOG.)
Quantisation: campaign BulkFP8 (fp8ref-verified). Errors are relRMS vs the fp32
originals unless stated. Sequence ideas (115-117, 131-133) run as simulations over
successive chunks of the captured Qwen4 activation pool - labelled as simulations.
Writes ~/fp8-2000-run-out/scale_lab3.json and prints a compact summary."""
import json, math, re, struct, time
import numpy as np
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
OUT = os.path.expanduser('~/fp8-2000-run-out')
R = {}

def build_table(ebits, mbits, bias, specials):
    emax_field = (1 << ebits) - 1
    vals, codes = [], []
    for c in range(128):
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
    return np.array(vals), np.array(codes, dtype=np.uint8)

class BulkFP8:
    def __init__(self, name, ebits, mbits, bias, specials):
        self.name, self.mbits, self.specials = name, mbits, specials
        self.vals, self.codes = build_table(ebits, mbits, bias, specials)
        self.max_finite = float(self.vals[-1])
        self.top_mid = float(self.vals[-1] + (self.vals[-1] - self.vals[-2]) / 2)
        self.inf_code = ((1 << ebits) - 1) << mbits
    def quantize_mag(self, x):
        v, c = self.vals, self.codes
        idx = np.searchsorted(v, x, side='left')
        idx_c = np.minimum(idx, len(v) - 1)
        exact = (idx < len(v)) & (v[idx_c] == x)
        hi_i = np.minimum(idx, len(v) - 1); lo_i = np.maximum(idx - 1, 0)
        d_lo = x - v[lo_i]; d_hi = v[hi_i] - x
        choose_hi = (d_hi < d_lo) | ((d_lo == d_hi) & (((c[lo_i] & ((1 << self.mbits) - 1)) % 2) == 1))
        pick = np.where(choose_hi, hi_i, lo_i)
        codes = np.where(exact, c[idx_c], c[pick]).copy(); deq = np.where(exact, v[idx_c], v[pick]).copy()
        kind = np.zeros(x.shape, dtype=np.uint8)
        over = x > self.max_finite
        if np.any(over):
            xo = x[over]
            if self.specials == 'ieee':
                is_inf = xo > self.top_mid
                codes[over] = np.where(is_inf, self.inf_code, int(c[-1])).astype(np.uint8)
                deq[over] = np.where(is_inf, np.inf, self.max_finite); kind[over] = is_inf.astype(np.uint8)
            else:
                codes[over] = int(c[-1]); deq[over] = self.max_finite
        return codes, deq, kind
    def quantize(self, x):
        x = np.asarray(x, dtype=np.float64)
        sign = (x < 0) | ((x == 0) & np.signbit(x))
        codes, deq, kind = self.quantize_mag(np.abs(x))
        codes = np.where(sign, codes | 0x80, codes).astype(np.uint8)
        deq = np.where(sign, -deq, deq)
        return np.where(x == 0, 0, codes).astype(np.uint8), np.where(x == 0, 0.0, deq), kind

E4 = BulkFP8('E4M3FN', 4, 3, 7, 'fn')
MAXF = E4.max_finite

def relrms(deq, x):
    x = np.asarray(x, dtype=np.float64); deq = np.asarray(deq, dtype=np.float64)
    d = float((x ** 2).sum())
    return math.sqrt(float(((deq - x) ** 2).sum()) / d) if d > 0 else 0.0

def q_scaled(x, s):
    """Quantise x with scalar or broadcastable scale array s (amax/MAXF convention)."""
    xf = np.asarray(x, dtype=np.float64)
    _, deq, _ = E4.quantize(xf / s)
    return deq * s

def block_q(x, block, scale_mode='amax'):
    xf = np.asarray(x, dtype=np.float64).ravel()
    n = (xf.size // block) * block
    xb = xf[:n].reshape(-1, block)
    amax = np.abs(xb).max(axis=1, keepdims=True)
    s = np.where(amax > 0, amax / MAXF, 1.0)
    out = (q_scaled(xb, s)).ravel()
    if n < xf.size:
        tail = xf[n:]
        st = np.abs(tail).max() / MAXF if np.abs(tail).max() > 0 else 1.0
        out = np.concatenate([out, q_scaled(tail, st)])
    return out

def load_bin(path):
    entries = {}
    with open(path, 'rb') as f:
        n = struct.unpack('<I', f.read(4))[0]
        for _ in range(n):
            nl = struct.unpack('<H', f.read(2))[0]
            name = f.read(nl).decode()
            f.read(16)
            nr = struct.unpack('<I', f.read(4))[0]
            entries[name] = np.frombuffer(f.read(4 * nr), dtype=np.float32).copy()
    return entries

SUFFIX = re.compile(r'\s*\((view|permuted|reshaped|transposed)\)\s*$')
def parse_name(name):
    n = name
    while SUFFIX.search(n):
        n = SUFFIX.sub('', n)
    m = re.match(r'^(.*)-(\d+)$', n)
    return (m.group(1), int(m.group(2))) if m else (n, None)

def class_map(entries):
    cm = {}
    for name, arr in entries.items():
        b, _ = parse_name(name)
        cm.setdefault(b, []).append((name, arr))
    return cm

def pool(cm, bases, cap=2_000_000, seed=11):
    parts = [arr for b in bases for _, arr in cm.get(b, [])]
    if not parts:
        return np.zeros(0, dtype=np.float32)
    x = np.concatenate(parts)
    if x.size > cap:
        x = x[np.random.default_rng(seed).choice(x.size, cap, replace=False)]
    return x

hb('loading captures')
QW = load_bin(f'{OUT}/act_qwen4.bin'); GL = load_bin(f'{OUT}/act_glimmer_base.bin')
QCM = class_map(QW); GCM = class_map(GL)
QW_ACT_BASES = ['norm', 'hc_norm', 'l_last', 'final_output', 'linear_attn_out', 'attn_output',
    'ffn_moe_gate', 'ffn_moe_up', 'ffn_moe_swiglu', 'ffn_moe_down', 'ffn_moe_out', 'ffn_moe_weighted',
    'ffn_gate', 'ffn_up', 'ffn_swiglu', 'ffn_out', 'ffn_shexp', 'ffn_shexp_gated',
    'linear_attn_qkvz', 'linear_attn_qkv_mixed', 'q_conv', 'k_conv', 'v_conv',
    'conv_output_silu', 'z', 'new_state', 'state_predelta', 'ple_embd', 'model.input_embed', 'result_norm']
QA = pool(QCM, QW_ACT_BASES)
FULL = np.fromfile(f'{OUT}/act_glimmer_base_full_ffn_norm-24.f32', dtype=np.float32)  # 6656 x 256 tokens
TOK = FULL.reshape(256, 6656)  # token-major: 256 tokens x 6656 channels
hb(f'QA {QA.size:,}; full tensor {FULL.size:,} as {TOK.shape}')

# ---- #112 block-size curve on the same activation tensor (full tensor + QA pool)
r112 = {}
for B in [16, 32, 64, 128]:
    r112[f'full_b{B}'] = relrms(block_q(FULL, B), FULL)
    r112[f'pool_b{B}'] = relrms(block_q(QA[:1_000_000], B), QA[:1_000_000])
R['112'] = r112; hb(f'#112 {r112}')

# ---- sequence simulation frame: QA pool split into 200 successive chunks
SEQ = QA[:200 * 8192].reshape(200, 8192).astype(np.float64)
chunk_amax = np.abs(SEQ).max(axis=1)
dyn_err = np.array([relrms(q_scaled(SEQ[i], chunk_amax[i] / MAXF), SEQ[i]) for i in range(200)])

# ---- #115 static (calibrated on first 10 chunks) vs dynamic per-tensor
s_static = chunk_amax[:10].max() / MAXF
stat_err = np.array([relrms(q_scaled(SEQ[i], s_static), SEQ[i]) for i in range(10, 200)])
R['115'] = {'static_err_mean': float(stat_err.mean()), 'dynamic_err_mean': float(dyn_err[10:].mean()),
            'ratio': float(stat_err.mean() / dyn_err[10:].mean()),
            'static_worst': float(stat_err.max()), 'dynamic_worst': float(dyn_err[10:].max())}
hb(f"#115 {R['115']}")

# ---- #116 delayed scaling: scale from max of previous W chunks
r116 = {}
for W in [1, 4, 16, 64]:
    errs = []
    for i in range(W, 200):
        s = chunk_amax[i - W:i].max() / MAXF
        errs.append(relrms(q_scaled(SEQ[i], s), SEQ[i]))
    r116[f'W{W}'] = float(np.mean(errs))
r116['dynamic'] = float(dyn_err.mean())
R['116'] = r116; hb(f'#116 {r116}')

# ---- #117 margin on delayed estimate (W=16): overflow events vs rounding error
r117 = {}
for mg in [0.0, 0.05, 0.10, 0.25, 0.50, 1.00]:
    errs, ovf = [], 0
    for i in range(16, 200):
        s = (chunk_amax[i - 16:i].max() / MAXF) * (1.0 + mg)
        scaled = SEQ[i] / s
        ovf += int((np.abs(scaled) > MAXF).sum())
        errs.append(relrms(q_scaled(SEQ[i], s), SEQ[i]))
    r117[f'm{mg}'] = {'err': float(np.mean(errs)), 'overflow_values': ovf}
R['117'] = r117; hb(f'#117 {r117}')

# ---- #131 smoothing: s_t from amax blended with previous amax (alpha), spike = worst chunk err
r131 = {}
for alpha in [0.0, 0.3, 0.5, 0.8, 1.0]:
    sm = chunk_amax[0]
    errs = []
    for i in range(1, 200):
        sm = alpha * chunk_amax[i] + (1 - alpha) * sm if alpha > 0 else chunk_amax[i - 1]
        errs.append(relrms(q_scaled(SEQ[i], sm / MAXF), SEQ[i]))
    r131[f'a{alpha}'] = {'mean': float(np.mean(errs)), 'worst': float(np.max(errs))}
r131['dynamic_worst'] = float(dyn_err[1:].max()); r131['dynamic_mean'] = float(dyn_err[1:].mean())
R['131'] = r131; hb(f'#131 {r131}')

# ---- #132 update cadence: token=8192-value chunk, microbatch=8 chunks, step=64 chunks
def cadence_err(every):
    errs, s = [], chunk_amax[0] / MAXF
    for i in range(200):
        if i % every == 0:
            s = chunk_amax[i] / MAXF
        errs.append(relrms(q_scaled(SEQ[i], s), SEQ[i]))
    return float(np.mean(errs))
R['132'] = {'per_token_chunk': {'err': cadence_err(1), 'scale_updates_per_200_chunks': 200},
            'per_microbatch_8': {'err': cadence_err(8), 'scale_updates_per_200_chunks': 25},
            'per_step_64': {'err': cadence_err(64), 'scale_updates_per_200_chunks': 4},
            'cost_note': 'cost counted as amax reductions: 1 per update over 8192 values each'}
hb(f"#132 {R['132']}")

# ---- #133 stale weight scale under simulated optimiser drift (random walk on a real tensor)
rng = np.random.default_rng(3)
W0 = TOK[:64].astype(np.float64).copy()  # real activation-shaped tensor as the drifting tensor
base_act_err = 0.0265  # Qwen4 activation e4m3fn baseline from A1 (#62 pools)
s0 = np.abs(W0).max() / MAXF
fresh0 = relrms(q_scaled(W0, s0), W0)
r133 = {'fresh_err': fresh0, 'per_step_rel_drift_std': 0.001}
W = W0.copy(); steps = None
for t in range(1, 2001):
    W = W * (1.0 + rng.normal(0, 0.001, W.shape))
    if t % 50 == 0:
        e_stale = relrms(q_scaled(W, s0), W)
        e_fresh = relrms(q_scaled(W, np.abs(W).max() / MAXF), W)
        if steps is None and (e_stale - e_fresh) > base_act_err:
            steps = t
        if t in (500, 1000, 2000):
            r133[f't{t}'] = {'stale': e_stale, 'fresh': e_fresh}
r133['steps_until_stale_minus_fresh_exceeds_baseline_act_err'] = steps
R['133'] = r133; hb(f'#133 {r133}')

# ---- #140 shared vs separate K/V scales (Glimmer Kcur_rope/Vcur + Qwen4 cache pools)
def kv_test(K, V):
    sK, sV = np.abs(K).max() / MAXF, np.abs(V).max() / MAXF
    sS = max(sK, sV)
    return {'K_separate': relrms(q_scaled(K, sK), K), 'K_shared': relrms(q_scaled(K, sS), K),
            'V_separate': relrms(q_scaled(V, sV), V), 'V_shared': relrms(q_scaled(V, sS), V),
            'amaxK': float(np.abs(K).max()), 'amaxV': float(np.abs(V).max())}
GK = pool(GCM, ['Kcur_rope'], cap=1_000_000); GV = pool(GCM, ['Vcur'], cap=1_000_000)
kb = [b for b in QCM if re.match(r'^cache_k_l\d+$', b)]; vb = [b for b in QCM if re.match(r'^cache_v_l\d+$', b)]
QK = pool(QCM, kb, cap=1_000_000); QV = pool(QCM, vb, cap=1_000_000)
R['140'] = {'glimmer': kv_test(GK, GV), 'qwen4_cache': kv_test(QK, QV)}
hb(f"#140 {R['140']}")

# ---- #141 shared Q/K/V activation scale (Glimmer projections)
GQ = pool(GCM, ['Qcur'], cap=1_000_000)
def shared3(A, B, C, names):
    ss = [np.abs(t).max() / MAXF for t in (A, B, C)]
    sS = max(ss)
    out = {}
    for t, s, nm in zip((A, B, C), ss, names):
        out[nm] = {'separate': relrms(q_scaled(t, s), t), 'shared': relrms(q_scaled(t, sS), t)}
    out['amax'] = {nm: float(np.abs(t).max()) for t, nm in zip((A, B, C), names)}
    return out
R['141'] = shared3(GQ, GK, GV, ['Q', 'K', 'V']); hb(f"#141 {R['141']}")

# ---- #151 token axis vs channel axis on the full tensor (256 tokens x 6656 channels)
xf = TOK.astype(np.float64)
s_tok = np.abs(xf).max(axis=1, keepdims=True) / MAXF
s_ch = np.abs(xf).max(axis=0, keepdims=True) / MAXF
R['151'] = {'per_token_err': relrms(q_scaled(xf, s_tok), xf),
            'per_channel_err': relrms(q_scaled(xf, s_ch), xf),
            'n_scales_token': 256, 'n_scales_channel': 6656}
hb(f"#151 {R['151']}")

# ---- #154 calibration mismatch: scale calibrated on one model's norm pool, applied to the other's
QWN = pool(QCM, ['norm', 'hc_norm'], cap=1_000_000); GLN = pool(GCM, ['attn_norm', 'ffn_norm'], cap=1_000_000)
def xfer(cal, dep):
    s_cal = np.abs(cal).max() / MAXF
    s_own = np.abs(dep).max() / MAXF
    return {'own': relrms(q_scaled(dep, s_own), dep), 'transferred': relrms(q_scaled(dep, s_cal), dep),
            'amax_cal': float(np.abs(cal).max()), 'amax_dep': float(np.abs(dep).max())}
R['154'] = {'cal_QW_apply_GL': xfer(QWN, GLN), 'cal_GL_apply_QW': xfer(GLN, QWN)}
hb(f"#154 {R['154']}")

# ---- #155 calibration samples until the static scale settles (within 1% of full-pool scale, stays)
pop = QA.astype(np.float64)
full_amax = np.abs(pop).max()
full_p999 = np.percentile(np.abs(pop), 99.9)
rng = np.random.default_rng(5)
order = rng.permutation(pop.size)
cum_max = np.maximum.accumulate(np.abs(pop[order]))
sizes = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576, 2097152]
def settle(stat_full, series):
    for n in sizes:
        if n <= pop.size and abs(series(n) - stat_full) / stat_full <= 0.01:
            if all(abs(series(m) - stat_full) / stat_full <= 0.01 for m in sizes if n <= m <= pop.size):
                return n
    return None
amax_series = lambda n: float(cum_max[n - 1])
p999_series = lambda n: float(np.percentile(np.abs(pop[order[:n]]), 99.9)) if n <= 262144 else float(full_p999)
R['155'] = {'amax_scale_settles_at_n': settle(full_amax, amax_series),
            'p999_scale_settles_at_n': settle(full_p999, p999_series),
            'amax_at_sizes': {str(n): float(cum_max[n - 1] / full_amax) for n in sizes if n <= pop.size}}
hb(f"#155 {R['155']}")

# ---- GPU lane timing: #121 pow2 vs free scales, #134 scaling overhead share,
# ---- #147 alignment, #148 partial blocks (torch lane)
import torch
torch.manual_seed(0)
dev = 'cuda'
def bench(fn, iters=50):
    for _ in range(5): fn()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(iters): fn()
    torch.cuda.synchronize()
    return (time.time() - t) / iters * 1000.0  # ms

A = torch.randn(2048, 4096, device=dev) * 0.05
B = torch.randn(4096, 2048, device=dev) * 0.05
def gemm_with_scale(sa_val):
    Aq = (A / sa_val).to(torch.float8_e4m3fn)
    Bq = (B.t().contiguous() / sa_val).to(torch.float8_e4m3fn).t()
    return torch._scaled_mm(Aq, Bq, scale_a=torch.tensor(sa_val, device=dev),
                            scale_b=torch.tensor(sa_val, device=dev), out_dtype=torch.float32)
t_free = bench(lambda: gemm_with_scale(0.0137))
t_pow2 = bench(lambda: gemm_with_scale(0.015625))  # 2^-6
err_free = relrms(block_q(QA[:500_000], 32), QA[:500_000])
xb = QA[:500_000].astype(np.float64).reshape(-1, 32)
s_free = np.abs(xb).max(axis=1, keepdims=True) / MAXF
s_pow2 = np.exp2(np.round(np.log2(s_free)))
err_pow2 = relrms((E4.quantize(xb / s_pow2)[1] * s_pow2).ravel(), QA[:500_000])
R['121'] = {'torch_scaled_mm_ms_free_scale': t_free, 'torch_scaled_mm_ms_pow2_scale': t_pow2,
            'speed_gain_pct': float(100 * (t_free - t_pow2) / t_free),
            'block32_err_free': err_free, 'block32_err_pow2': err_pow2}
hb(f"#121 {R['121']}")

def scale_pass(x, block=128):
    xb = x.reshape(-1, block)
    amax = xb.abs().amax(dim=1, keepdim=True)
    s = torch.where(amax > 0, amax / MAXF, torch.ones_like(amax))
    return (xb / s).to(torch.float8_e4m3fn), s
X = torch.randn(2048, 4096, device=dev) * 0.05
t_scale = bench(lambda: scale_pass(X))
t_gemm = bench(lambda: gemm_with_scale(0.0137))
R['134'] = {'amax_scale_pass_ms_2048x4096_block128': t_scale, 'gemm_ms_same_shape': t_gemm,
            'share_pct': float(100 * t_scale / (t_scale + t_gemm))}
hb(f"#134 {R['134']}")

# #147: aligned (block 256 = tile K) vs straddling (block 96) quantise-pass timing + scale-load counts
t_al = bench(lambda: scale_pass(X, block=256))
t_st = bench(lambda: scale_pass(X, block=96))
R['147'] = {'quantise_pass_ms_aligned256': t_al, 'quantise_pass_ms_straddle96': t_st,
            'scale_segments_per_256_tile': {'aligned': 1, 'straddle96': 3},
            'note': 'a 256-wide K tile spans exactly 1 block at block=256, and 3 block segments at block=96 (96+96+64)'}
hb(f"#147 {R['147']}")

# #148: K=1000, block=128 -> 7 full blocks + 104-value tail; tail own scale vs inherited scale
x148 = QA[:1000].astype(np.float64)
own = block_q(x148, 128)  # reference/torch-harness semantics: tail gets its own scale
xb8 = x148[:896].reshape(-1, 128)
s8 = np.abs(xb8).max(axis=1, keepdims=True) / MAXF
tail_inherit = np.concatenate([(E4.quantize(xb8 / s8)[1] * s8).ravel(),
                               E4.quantize(x148[896:] / float(s8[-1]))[1] * float(s8[-1])])
R['148'] = {'tail_own_scale_err': relrms(own, x148), 'tail_inherited_scale_err': relrms(tail_inherit, x148),
            'lanes': 'numpy reference and the torch cast harness both give the partial block its own amax scale; '
                     'torch _scaled_mm accepts only per-tensor/per-row scales in this stack, so partial blocks never reach the GEMM lane'}
hb(f"#148 {R['148']}")

json.dump(R, open(f'{OUT}/scale_lab3.json', 'w'), indent=1, default=float)
hb('SCALE-LAB3 DONE')
print(json.dumps(R, indent=1, default=float)[:6000], flush=True)
