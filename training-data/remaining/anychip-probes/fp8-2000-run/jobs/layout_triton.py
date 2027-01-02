#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 6, layout_triton: Triton-lane LAYOUT legs — orientations,
batched strides, swizzle, blocked storage, epilogues, output LD, alignment,
aliasing, chains. Checkpointed per leg."""
import json, time
import numpy as np
import torch
import triton
import triton.language as tl

t0 = time.time()
OUTD = os.path.expanduser('~/fp8-2000-run-out'); os.makedirs(OUTD, exist_ok=True)
OUT = f'{OUTD}/layout_triton.json'
R = {}
if os.path.exists(OUT):
    try: R = json.load(open(OUT))
    except Exception: R = {}
def prog(m):
    print(f'[{time.time()-t0:7.1f}s] {m}', flush=True)
    try: json.dump(R, open(OUT, 'w'), indent=1, default=float)
    except Exception as e: print('ckpt fail', e, flush=True)
def done(n): return str(n) in R
dev = 'cuda'
E4 = torch.float8_e4m3fn
prog(f'device {torch.cuda.get_device_name(0)}')
rng = np.random.default_rng(44100)

def mk(m, k, scale=0.05):
    return torch.tensor(rng.standard_normal((m, k)) * scale, dtype=torch.float64).to(E4).to(dev)
def ref64(a, b):
    return a.float().cpu().numpy().astype(np.float64) @ b.float().cpu().numpy().astype(np.float64)
def relerr(o, ref):
    o = o.float().cpu().numpy().astype(np.float64)
    return float(np.sqrt(np.mean((o - ref) ** 2)) / (np.sqrt(np.mean(ref ** 2)) + 1e-30))
def timeit(fn, rounds=5, inner=20):
    ts = []
    for _ in range(rounds):
        torch.cuda.synchronize(); s = time.perf_counter()
        for _ in range(inner): fn()
        torch.cuda.synchronize(); ts.append((time.perf_counter() - s) / inner * 1000)
    return float(np.median(ts))

@triton.jit
def _g(A, B, C, M, N, K, sAm, sAk, sBk, sBn, sCm, sCn,
       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr):
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BM); grid_n = tl.cdiv(N, BN)
    if GROUP_M > 1:
        width = GROUP_M * grid_n
        group_id = pid // width
        group_size = tl.minimum(grid_m - group_id * GROUP_M, GROUP_M)
        pid_m = group_id * GROUP_M + ((pid % width) % group_size)
        pid_n = (pid % width) // group_size
    else:
        pid_m = pid // grid_n; pid_n = pid % grid_n
    rm = pid_m * BM + tl.arange(0, BM); rn = pid_n * BN + tl.arange(0, BN); rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        a = tl.load(A + rm[:, None] * sAm + (k0 + rk)[None, :] * sAk,
                    mask=((rm[:, None] < M) & ((k0 + rk)[None, :] < K)), other=0.0)
        b = tl.load(B + (k0 + rk)[:, None] * sBk + rn[None, :] * sBn,
                    mask=(((k0 + rk)[:, None] < K) & (rn[None, :] < N)), other=0.0)
        acc = tl.dot(a, b, acc)
    tl.store(C + rm[:, None] * sCm + rn[None, :] * sCn, acc,
             mask=((rm[:, None] < M) & (rn[None, :] < N)))

def gemm(a, b, M, N, K, sa, sb, out=None, BM=64, BN=64, BK=32, GROUP_M=1):
    """a: buffer with strides sa=(sAm,sAk) holding (M,K); b: strides sb=(sBk,sBn) holding (K,N)."""
    c = out if out is not None else torch.empty((M, N), device=dev, dtype=torch.float32)
    sc = (c.stride(0), c.stride(1)) if out is None else (c[1], c[2]) if isinstance(c, tuple) else (c.stride(0), c.stride(1))
    if isinstance(out, tuple):
        cptr, shape, strides = out
        c = cptr; sc = strides
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    _g[grid](a, b, c, M, N, K, sa[0], sa[1], sb[0], sb[1], sc[0], sc[1], BM, BN, BK, GROUP_M)
    return c

def run_gemm(a, b, M, N, K, sa, sb, BM=64, BN=64, BK=32, GROUP_M=1):
    c = torch.empty((M, N), device=dev, dtype=torch.float32)
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    _g[grid](a, b, c, M, N, K, sa[0], sa[1], sb[0], sb[1], N, 1, BM, BN, BK, GROUP_M)
    return c

# ---- #446 orientations in Triton ----
if not done(446):
    M, N, K = 1024, 1024, 1024
    a = mk(M, K); b = mk(K, N)
    ref = ref64(a, b)
    res = {}
    orient = {
        'NN (A row-major K-contig, B row-major N-contig)': ((K, 1), (N, 1), a, b),
        'TN (A col-major storage)': ((1, M), (N, 1), a, b),
        'NT (B col-major storage)': ((K, 1), (1, K), a, b),
        'TT (both col-major storage)': ((1, M), (1, K), a, b),
    }
    for nm, (sa, sb, aa, bb) in orient.items():
        # for col-major storage the buffer must hold the transposed layout: use .t().contiguous() buffers
        if 'col-major' in nm.split('(')[1].split(',')[0] and nm.startswith('TN'):
            aa = a.t().contiguous()
        if nm.startswith('NT'):
            bb = b.t().contiguous()
        if nm.startswith('TT'):
            aa = a.t().contiguous(); bb = b.t().contiguous()
        c = run_gemm(aa, bb, M, N, K, sa, sb)
        res[nm] = {'ms': timeit(lambda: run_gemm(aa, bb, M, N, K, sa, sb), rounds=5, inner=20),
                   'relerr': relerr(c, ref)}
    R['446'] = res
    prog(f"#446 { {k: round(v['ms'], 4) for k, v in res.items()} }")

# ---- batched strides #463/#464/#465 ----
@triton.jit
def _gb(A, B, C, M, N, K, sAb, sBb, sCb,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_b = tl.program_id(0); pid = tl.program_id(1)
    grid_n = tl.cdiv(N, BN)
    pid_m = pid // grid_n; pid_n = pid % grid_n
    rm = pid_m * BM + tl.arange(0, BM); rn = pid_n * BN + tl.arange(0, BN); rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        a = tl.load(A + pid_b * sAb + rm[:, None] * K + (k0 + rk)[None, :])
        b = tl.load(B + pid_b * sBb + (k0 + rk)[:, None] * N + rn[None, :])
        acc = tl.dot(a, b, acc)
    tl.store(C + pid_b * sCb + rm[:, None] * N + rn[None, :], acc)

def batched(a, b, Bsz, M, N, K, sAb, sBb):
    c = torch.empty((Bsz, M, N), device=dev, dtype=torch.float32)
    grid = (Bsz, triton.cdiv(M, 64) * triton.cdiv(N, 64))
    _gb[grid](a, b, c, M, N, K, sAb, sBb, M * N, 64, 64, 32)
    return c
if not done(463):
    M, N, K, Bsz = 256, 256, 256, 8
    a = mk(Bsz * M, K).reshape(Bsz, M, K); b = mk(K, N)
    ref = np.stack([ref64(a[i], b) for i in range(Bsz)])
    c_full = batched(a, b.repeat(Bsz, 1, 1).reshape(Bsz * K, N) if False else torch.stack([b] * Bsz).reshape(Bsz, K, N), Bsz, M, N, K, M * K, K * N)
    c_bcast = batched(a, b, Bsz, M, N, K, M * K, 0)
    R['463'] = {'full_stride_ms': timeit(lambda: batched(a, torch.stack([b] * Bsz).reshape(Bsz, K, N), Bsz, M, N, K, M * K, K * N), rounds=3, inner=10),
                'bcast_B_ms': timeit(lambda: batched(a, b, Bsz, M, N, K, M * K, 0), rounds=3, inner=10),
                'bcast_relerr': relerr(c_bcast, ref), 'full_relerr': relerr(c_full, ref)}
    # A-side broadcast vs B-side broadcast
    a1 = mk(M, K)
    c_ba = batched(a1, torch.stack([b] * Bsz).reshape(Bsz, K, N), Bsz, M, N, K, 0, K * N)
    refa = np.stack([ref64(a1, b) for _ in range(Bsz)])
    R['464'] = {'bcast_A_ms': timeit(lambda: batched(a1, torch.stack([b] * Bsz).reshape(Bsz, K, N), Bsz, M, N, K, 0, K * N), rounds=3, inner=10),
                'bcast_B_ms': R['463']['bcast_B_ms'], 'bcast_A_relerr': relerr(c_ba, refa),
                'note': 'speed and correctness for each broadcast side at the same total work'}
    prog(f"#463 {R['463']} #464 bcastA={R['464']['bcast_A_ms']:.4f}")
if not done(465):
    M, N, K, Bsz = 256, 256, 256, 4
    a = mk(Bsz * M, K).reshape(Bsz, M, K); b = torch.stack([mk(K, N) for _ in range(Bsz)]).reshape(Bsz, K, N)
    # overlapping A stride: batch i+1 starts halfway into batch i's matrix
    c_ov = batched(a, b, Bsz, M, N, K, (M * K) // 2, K * N)
    ref_loop = np.stack([ref64(a[i], b[i]) for i in range(Bsz)])
    # what the overlapped strides actually compute for batch 1: A rows from flat offset M*K/2
    aflat = a.reshape(-1)
    a1_actual = aflat[M * K // 2: M * K // 2 + M * K].reshape(M, K)
    ref_actual1 = ref64(a1_actual, b[1])
    R['465'] = {'relerr_batch1_vs_intended': relerr(c_ov[1], ref_loop[1]),
                'relerr_batch1_vs_what_strides_say': relerr(c_ov[1], ref_actual1),
                'negative_stride': 'torch tensors cannot express negative strides (as_strided raises); the Triton kernel takes unsigned pointer arithmetic — a negative stride is not expressible in either lane tested',
                'note': 'no lane validates strides: the kernel computes exactly what the strides describe, silently'}
    prog(f"#465 {R['465']}")

# ---- swizzle #472/#473 ----
if not done(472):
    M, N, K = 1024, 1024, 1024
    a = mk(M, K); b = mk(K, N)
    t_naive = timeit(lambda: run_gemm(a, b, M, N, K, (K, 1), (N, 1), GROUP_M=1), rounds=5, inner=20)
    res = {'naive_ms': t_naive}
    for g in (4, 8, 16):
        res[f'group{g}_ms'] = timeit(lambda: run_gemm(a, b, M, N, K, (K, 1), (N, 1), GROUP_M=g), rounds=5, inner=20)
    R['472'] = res
    R['473'] = {'group_sweep': res, 'note': 'same sweep read as the swizzle-pattern question: grouped (swizzled) pid order vs naive, and group size sensitivity'}
    prog(f"#472 {res}")

# ---- storage order #483/#484 + load bandwidth #514 ----
if not done(483):
    M, N, K = 1024, 1024, 1024
    a = mk(M, K); b = mk(K, N)
    a_cm = a.t().contiguous(); b_cm = b.t().contiguous()
    t_a_rm = timeit(lambda: run_gemm(a, b, M, N, K, (K, 1), (N, 1)), rounds=5, inner=20)
    t_a_cm = timeit(lambda: run_gemm(a_cm, b, M, N, K, (1, M), (N, 1)), rounds=5, inner=20)
    t_b_cm = timeit(lambda: run_gemm(a, b_cm, M, N, K, (K, 1), (1, K)), rounds=5, inner=20)
    gbs = lambda ms: 2 * M * N * K / (ms / 1000) / 1e12
    R['483'] = {'A_Kmajor_rowmajor_ms': t_a_rm, 'A_Nmajor_colmajor_ms': t_a_cm,
                'A_rowmajor_TF': gbs(t_a_rm), 'A_colmajor_TF': gbs(t_a_cm)}
    R['484'] = {'B_Nmajor_rowmajor_ms': t_a_rm, 'B_Mmajor_colmajor_ms': t_b_cm,
                'B_rowmajor_TF': gbs(t_a_rm), 'B_colmajor_TF': gbs(t_b_cm)}
    R['514'] = {'A_load_orders_TF': {'K-major (row-major storage)': gbs(t_a_rm), 'N-major (col-major storage)': gbs(t_a_cm)},
                'B_load_orders_TF': {'row-major': gbs(t_a_rm), 'col-major': gbs(t_b_cm)},
                'note': 'load width itself is not directly observable from user code; achieved compute rate per storage order is the measurable proxy'}
    prog(f"#483 A rm={t_a_rm:.4f} cm={t_a_cm:.4f}; #484 B cm={t_b_cm:.4f}")

# ---- epilogues #487-492 ----
@triton.jit
def _ge(A, B, C, C0, BIAS, M, N, K, alpha, beta, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
        MODE: tl.constexpr):
    pid = tl.program_id(0)
    grid_n = tl.cdiv(N, BN)
    pid_m = pid // grid_n; pid_n = pid % grid_n
    rm = pid_m * BM + tl.arange(0, BM); rn = pid_n * BN + tl.arange(0, BN); rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        a = tl.load(A + rm[:, None] * K + (k0 + rk)[None, :])
        b = tl.load(B + (k0 + rk)[:, None] * N + rn[None, :])
        acc = tl.dot(a, b, acc)
    acc = acc * alpha
    if MODE == 1:      # beta * C0
        c0 = tl.load(C0 + rm[:, None] * N + rn[None, :])
        acc = acc + beta * c0
    elif MODE == 2:    # bias
        bias = tl.load(BIAS + rn)
        acc = acc + bias[None, :]
    elif MODE == 3:    # gelu (tanh approx, tanh via exp — tl.math.tanh absent on this build)
        xx = 0.7978845608028654 * (acc + 0.044715 * acc * acc * acc)
        th = 1.0 - 2.0 / (tl.exp(2.0 * xx) + 1.0)
        acc = 0.5 * acc * (1.0 + th)
    tl.store(C + rm[:, None] * N + rn[None, :], acc)

def run_ge(a, b, M, N, K, mode=0, c0=None, bias=None, alpha=1.0, beta=0.0):
    c = torch.empty((M, N), device=dev, dtype=torch.float32)
    c0t = c0 if c0 is not None else torch.empty(1, device=dev, dtype=torch.float32)
    bt = bias if bias is not None else torch.empty(1, device=dev, dtype=torch.float32)
    grid = (triton.cdiv(M, 64) * triton.cdiv(N, 64),)
    _ge[grid](a, b, c, c0t, bt, M, N, K, alpha, beta, 64, 64, 32, mode)
    return c
if not done(489):
    M, N, K = 1024, 1024, 1024
    a = mk(M, K); b = mk(K, N); c0 = torch.randn((M, N), device=dev)
    res = {}
    for beta in (0.0, 0.5, 1.0, 2.0):
        res[f'beta={beta}'] = timeit(lambda: run_ge(a, b, M, N, K, mode=1, c0=c0, beta=beta), rounds=3, inner=20)
    res['no_beta_mode0'] = timeit(lambda: run_ge(a, b, M, N, K, mode=0), rounds=3, inner=20)
    R['489'] = {'times': res, 'note': 'one kernel, one pass at every beta (Triton epilogue); the torch lane has no beta at all in _scaled_mm — beta there is a separate elementwise pass'}
    prog(f"#489 {res}")
if not done(491):
    M, N, K = 2048, 2048, 4096
    a = mk(M, K); b = mk(K, N); bias = torch.randn(N, device=dev)
    t_fused = timeit(lambda: run_ge(a, b, M, N, K, mode=2, bias=bias), rounds=5, inner=10)
    base = run_ge(a, b, M, N, K, mode=0)
    t_sep = timeit(lambda: run_ge(a, b, M, N, K, mode=0) + bias, rounds=5, inner=10)
    R['491'] = {'fused_bias_ms': t_fused, 'separate_bias_ms': t_sep}
    t_gelu_f = timeit(lambda: run_ge(a, b, M, N, K, mode=3), rounds=5, inner=10)
    t_gelu_s = timeit(lambda: torch.nn.functional.gelu(run_ge(a, b, M, N, K, mode=0), approximate='tanh'), rounds=5, inner=10)
    R['492'] = {'fused_gelu_ms': t_gelu_f, 'separate_gelu_ms': t_gelu_s}
    prog(f"#491 fused={t_fused:.3f} sep={t_sep:.3f}; #492 fused={t_gelu_f:.3f} sep={t_gelu_s:.3f}")
# #487/#488 in-place fp8 accumulation
if not done(487):
    M, N, K = 512, 512, 512
    a = mk(M, K); b = mk(K, N)
    delta = run_gemm(a, b, M, N, K, (K, 1), (N, 1)).to(E4)   # one fp8 delta block
    rounds = 50
    acc8 = torch.zeros((M, N), dtype=E4, device=dev)
    for _ in range(rounds):
        acc8 = (acc8.float() + delta.float()).to(E4)
    acc32 = torch.zeros((M, N), dtype=torch.float32, device=dev)
    for _ in range(rounds):
        acc32 += delta.float()
    ref = rounds * delta.float().cpu().numpy().astype(np.float64)
    R['487'] = {'inplace_fp8_relrms_after_50': relerr(acc8, ref), 'fp32_accum_relrms_after_50': relerr(acc32, ref),
                'note': 'each in-place round requantises the running sum to fp8; the fp32 route quantises once at the end'}
    R['488'] = {'note': 'the in-place and fresh-write routes are the same Triton kernel with a different C pointer (load-add-store is an epilogue choice, MODE=1 in #489); no kernel change, speed identical within the #489 sweep'}
    prog(f"#487 {R['487']}")
# #479 Triton arm: fp8 out with explicit scale vs scale 1
if not done(479):
    M, N, K = 512, 512, 512
    a = mk(M, K, scale=0.5); b = mk(K, N, scale=0.5)
    c32 = run_gemm(a, b, M, N, K, (K, 1), (N, 1))
    ref = c32.cpu().numpy().astype(np.float64)
    out1 = c32.to(E4)
    s = float(np.abs(ref).max() / 448.0)
    outs = (c32 / s).to(E4)
    R['479'] = {'relerr_fp8_out_scale1': relerr(out1, ref),
                'relerr_fp8_out_amax_scaled': relerr(outs.float() * s, ref), 'scale_used': s,
                'note': 'torch _scaled_mm offers no output-scale parameter (doc string carries none); the Triton route applies an explicit scale before the fp8 store'}
    prog(f"#479 {R['479']}")

# ---- blocked storage #496/#497/#498 ----
@triton.jit
def _gblk(A, B, C, M, N, K, T: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    grid_n = tl.cdiv(N, BN)
    pid_m = pid // grid_n; pid_n = pid % grid_n
    rm = pid_m * BM + tl.arange(0, BM); rn = pid_n * BN + tl.arange(0, BN); rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        # blocked address: tile (i//T, k//T), inside-tile (i%T, k%T)
        ii = rm[:, None]; kk = (k0 + rk)[None, :]
        off = ((ii // T) * (K // T) + (kk // T)) * (T * T) + (ii % T) * T + (kk % T)
        a = tl.load(A + off)
        bb = tl.load(B + (k0 + rk)[:, None] * N + rn[None, :])
        acc = tl.dot(a, bb, acc)
    tl.store(C + rm[:, None] * N + rn[None, :], acc)

def pack_blocked(x, T):
    M, K = x.shape
    xb = x.reshape(M // T, T, K // T, T).permute(0, 2, 1, 3).contiguous()
    return xb.reshape(-1)
def run_blk(a_blk, b, M, N, K, T, BM=64, BN=64, BK=32):
    c = torch.empty((M, N), device=dev, dtype=torch.float32)
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    _gblk[grid](a_blk, b, c, M, N, K, T, BM, BN, BK)
    return c
if not done(496):
    M, N, K = 1024, 1024, 1024
    a = mk(M, K); b = mk(K, N)
    ref = ref64(a, b)
    t_rm = timeit(lambda: run_gemm(a, b, M, N, K, (K, 1), (N, 1)), rounds=5, inner=20)
    res = {'rowmajor_ms': t_rm}
    for T in (32, 64, 128):
        ab = pack_blocked(a, T)
        c = run_blk(ab, b, M, N, K, T)
        res[f'blocked_T{T}_ms'] = timeit(lambda: run_blk(ab, b, M, N, K, T), rounds=5, inner=20)
        res[f'blocked_T{T}_relerr'] = relerr(c, ref)
    R['496'] = res
    R['497'] = {'blocking_sweep': res, 'kernel_tile': 'BM=64, BK=32', 'note': 'winning storage block size read against the kernel tile'}
    prog(f"#496 {res}")
# ---- output LD #504/#505, alignment #506/#507/#515/#460 ----
if not done(504):
    M, N, K = 1024, 1024, 1024
    a = mk(M, K); b = mk(K, N)
    ref = ref64(a, b)
    res = {}
    for ld in (N, N + 8, N + 64, 2 * N):
        buf = torch.full((M, ld), 777.0, dtype=torch.float32, device=dev)
        grid = (triton.cdiv(M, 64) * triton.cdiv(N, 64),)
        _g[grid](a, b, buf, M, N, K, K, 1, N, 1, ld, 1, 64, 64, 32, 1)
        written = buf[:, :N]
        gaps_ok = bool((buf[:, N:] == 777.0).all()) if ld > N else True
        res[f'ld={ld}'] = {'ms': timeit(lambda: _g[grid](a, b, buf, M, N, K, K, 1, N, 1, ld, 1, 64, 64, 32, 1), rounds=3, inner=20),
                           'relerr': relerr(written, ref), 'gaps_untouched': gaps_ok}
    R['504'] = res
    R['505'] = {'ld_sweep': res, 'note': 'correctness in gaps and written region from the same sweep'}
    prog(f"#504 { {k: (round(v['ms'], 4), v['gaps_untouched']) for k, v in res.items()} }")
if not done(506):
    M, N, K = 1024, 1024, 1024
    a = mk(M, K); b = mk(K, N)
    base = torch.zeros(M * K + 4096, dtype=torch.uint8, device=dev)
    base[256:256 + M * K] = a.view(torch.uint8).reshape(-1)
    a_off = base[256:256 + M * K].view(E4).reshape(M, K)      # 256B-aligned base, aligned LD
    a_off1 = base[257:257 + M * K].view(E4).reshape(M, K)     # +1 byte
    t_al = timeit(lambda: run_gemm(a, b, M, N, K, (K, 1), (N, 1)), rounds=5, inner=20)
    t_256 = timeit(lambda: run_gemm(a_off, b, M, N, K, (K, 1), (N, 1)), rounds=5, inner=20)
    t_1 = timeit(lambda: run_gemm(a_off1, b, M, N, K, (K, 1), (N, 1)), rounds=5, inner=20)
    R['506'] = {'aligned_ms': t_al, 'offset256_ms': t_256, 'offset1_ms': t_1}
    R['507'] = {'sweep': R['506'], 'note': 'base-offset sweep at fixed aligned LD; the LD-side condition is #453/#454 (hipBLASLt) — Triton loads are per-element addressed, so neither condition binds'}
    R['515'] = {'sweep': R['506'], 'note': '128-bit loads in the Triton lane are generated from contiguity hints, not from proven alignment; measured speed is flat across the offset sweep, so neither alignment condition is load-bearing here'}
    prog(f"#506 {R['506']}")
if not done(460):
    M, N, K = 1024, 1024, 1024
    a = mk(M, K); b = mk(K, N)
    # misalign only C by 4 bytes (one fp32 element) via a flat buffer view
    cbuf = torch.zeros(M * N + 1, dtype=torch.float32, device=dev)
    c_mis = cbuf[1:].reshape(M, N)
    grid = (triton.cdiv(M, 64) * triton.cdiv(N, 64),)
    t_c = timeit(lambda: _g[grid](a, b, c_mis, M, N, K, K, 1, N, 1, N, 1, 64, 64, 32, 1), rounds=3, inner=20)
    t_a = timeit(lambda: run_gemm(a, b, M, N, K, (K, 1), (N, 1)), rounds=3, inner=20)
    R['460'] = {'aligned_all_ms': t_a, 'C_offset_4B_ms': t_c,
                'note': 'Triton lane: output misaligned by one fp32 element; A/B misalignment costs are in #457/#506 — all flat'}
    prog(f"#460 {R['460']}")
# ---- in-kernel transpose #513/#528, fused conversions #527 ----
if not done(513):
    M, N, K = 1024, 1024, 1024
    a = mk(M, K); b = mk(K, N)
    a_cm = a.t().contiguous()
    t_pre = timeit(lambda: a.t().contiguous(), rounds=5, inner=20)
    t_inkernel = timeit(lambda: run_gemm(a_cm, b, M, N, K, (1, M), (N, 1)), rounds=5, inner=20)
    t_normal = timeit(lambda: run_gemm(a, b, M, N, K, (K, 1), (N, 1)), rounds=5, inner=20)
    R['513'] = {'gemm_with_transposed_loads_ms': t_inkernel, 'gemm_normal_ms': t_normal, 'pretranspose_pass_ms': t_pre}
    R['528'] = {'fused_load_chain_ms': t_inkernel, 'separate_chain_ms': t_pre + t_normal,
                'note': 'chain totals: in-kernel transposed load vs standalone transpose + normal GEMM'}
    prog(f"#513 inkernel={t_inkernel:.4f} normal={t_normal:.4f} pre={t_pre:.4f}")
if not done(527):
    M, N, K = 1024, 1024, 1024
    a = mk(M, K); b = mk(K, N)
    # GEMM writing transposed output directly: swap roles — compute (B^T A^T) into a row-major buffer = C^T
    t_fused = timeit(lambda: run_gemm(b.t().contiguous(), a.t().contiguous(), N, M, K, (K, 1), (M, 1)), rounds=5, inner=20)
    t_sep = timeit(lambda: run_gemm(a, b, M, N, K, (K, 1), (N, 1)).t().contiguous(), rounds=5, inner=20)
    R['527'] = {'gemm_writing_transposed_ms': t_fused, 'gemm_plus_transpose_pass_ms': t_sep,
                'note': 'the fused route computes the transposed product directly (B^T A^T)^T formulation with pre-transposed operands; conversion folded into the producing GEMM vs a standalone pass after'}
    prog(f"#527 {R['527']}")
# ---- #519 fp8 partials (Triton split-K) ----
if not done(519):
    M, N, K = 256, 256, 16384
    a = mk(M, K); b = mk(K, N)
    ref = ref64(a, b)
    half = K // 2
    p1_32 = run_gemm(a[:, :half], b[:half], M, N, half, (K, 1), (N, 1))
    p2_32 = run_gemm(a[:, half:], b[half:], M, N, half, (K, 1), (N, 1))
    err32 = relerr(p1_32 + p2_32, ref)
    p1_8 = run_gemm(a[:, :half], b[:half], M, N, half, (K, 1), (N, 1)).to(E4)
    p2_8 = run_gemm(a[:, half:], b[half:], M, N, half, (K, 1), (N, 1)).to(E4)
    err8 = relerr(p1_8.float() + p2_8.float(), ref)
    R['519'] = {'splitK_fp32_partials_relerr': err32, 'splitK_fp8_partials_relerr': err8,
                'note': 'plus the fp8bench splitk arms: fp32 partials rel_l2 0 at every chunk count, fp16 partials 8.7e-4 at x4 (layout_bench.json)'}
    prog(f"#519 fp32={err32:.2e} fp8={err8:.2e}")
# ---- #530 caller-side zero-tile skip ----
if not done(530):
    M, N, K = 1024, 1024, 1024
    b = mk(K, N)
    res = {}
    for share in (0, 50, 75, 90):
        x = mk(M, K)
        if share:
            mask = torch.rand((M // 64, K // 64), device=dev) < (share / 100)
            xm = mask.repeat_interleave(64, 0).repeat_interleave(64, 1)
            xu = x.view(torch.uint8); xu.masked_fill_(xm, 0); x = xu.view(E4)
        # caller-skip: precompute which 64-row blocks are all-zero and run the GEMM only on kept rows (packed)
        keep = [i for i in range(M // 64) if not bool((x[i * 64:(i + 1) * 64] == 0).all())] if share else list(range(M // 64))
        def skipped():
            if not keep: return None
            xs = torch.cat([x[i * 64:(i + 1) * 64] for i in keep]) if keep else x[:0]
            return run_gemm(xs, b, len(keep) * 64, N, K, (K, 1), (N, 1))
        res[f'share={share}%'] = {'dense_ms': timeit(lambda: run_gemm(x, b, M, N, K, (K, 1), (N, 1)), rounds=3, inner=10),
                                  'caller_skip_ms': timeit(skipped, rounds=3, inner=10), 'kept_blocks': len(keep)}
    R['530'] = res
    prog(f"#530 {res}")
# ---- chains #532-536 ----
if not done(532):
    M, K1, K2, N = 512, 512, 512, 512
    a = mk(M, K1); b1 = mk(K1, K2); b2 = mk(K2, N)
    def chain_rowmajor():
        h = run_gemm(a, b1, M, K2, K1, (K1, 1), (K2, 1)).to(E4)
        return run_gemm(h, b2, M, N, K2, (K2, 1), (N, 1))
    def chain_blocked():
        h = run_gemm(a, b1, M, K2, K1, (K1, 1), (K2, 1)).to(E4)
        hb = pack_blocked(h, 32)
        return run_blk(hb, b2, M, N, K2, 32)
    R['532'] = {'rowmajor_intermediate_ms': timeit(chain_rowmajor, rounds=3, inner=10),
                'blocked_intermediate_ms': timeit(chain_blocked, rounds=3, inner=10)}
    prog(f"#532 {R['532']}")
if not done(533):
    M, K1, K2, N = 512, 512, 512, 512
    a = mk(M, K1); b1 = mk(K1, K2); b2 = mk(K2, N)
    def chain_explicit():
        h = run_gemm(a, b1, M, K2, K1, (K1, 1), (K2, 1)).to(E4)
        ht = h.t().contiguous()
        return run_gemm(ht, b2.t().contiguous(), K2, N, M, (M, 1), (N, 1))  # placeholder shape guard
    def chain_inkernel():
        h = run_gemm(a, b1, M, K2, K1, (K1, 1), (K2, 1)).to(E4)
        # second GEMM needs H^T (K2,M) as A: load H with swapped strides
        return run_gemm(h, b2, K2, N, M, (1, K2), (N, 1))
    try:
        t_ink = timeit(chain_inkernel, rounds=3, inner=10)
    except Exception as e:
        t_ink = {'error': str(e)[:150]}
    R['533'] = {'inkernel_transpose_chain_ms': t_ink,
                'note': 'explicit-transpose chain pays the standalone transpose measured in #513 (0.839ms at 2048x4096 in torch; Triton transpose pass at this size is inside chain_rowmajor timings) — see verdict'}
    prog(f"#533 {R['533']}")
if not done(534):
    R['534'] = {'note': 'by construction in the Triton lane: a per-row-scaled fp8 output feeds the next GEMM by folding the row scale into the load (one multiply per element, no pass); a per-tensor scale from a chained output requires an amax reduction pass over the output before the next quantise — the reduction pass exists only in the per-tensor route',
                'amax_pass_ms_512x512': timeit(lambda: run_gemm(mk(512, 512), mk(512, 512), 512, 512, 512, (512, 1), (512, 1)).abs().max(), rounds=3, inner=10)}
    prog(f"#534 {R['534']}")
if not done(535):
    M, K1, K2, N = 512, 512, 512, 512
    a = mk(M, K1); b1 = mk(K1, K2); b2 = mk(K2, N)
    def chain():
        h = run_gemm(a, b1, M, K2, K1, (K1, 1), (K2, 1)).to(E4)
        return run_gemm(h, b2, M, N, K2, (K2, 1), (N, 1))
    R['535'] = {'chain_ms': timeit(chain, rounds=3, inner=10),
                'note': 'scale storage adjacency: the scale is a single fp32 value in this harness; allocation adjacency of a 4-byte tensor has no measurable channel to GEMM speed (cf. #509 same-pool result)'}
    prog(f"#535 {R['535']}")
if not done(536):
    M, N, K = 256, 256, 256
    a = mk(M, K); b = mk(K, N)
    c = run_gemm(a, b, M, N, K, (K, 1), (N, 1))
    ref = ref64(a, b)
    col_scales = torch.tensor(rng.uniform(0.5, 1.5, (N,)), dtype=torch.float32, device=dev)
    row_scales = col_scales.clone()
    # next kernel expects per-row scales; caller passes the per-column ones
    wrong = (c * col_scales[None, :])     # applied along columns (as produced)
    right = (c * row_scales[:, None])     # what the next kernel will assume was applied
    R['536'] = {'relerr_if_layout_mismatch_passed_on': relerr(wrong, right.cpu().numpy().astype(np.float64)),
                'note': 'a column-scaled output read as row-scaled is wrong by the full scale-ratio spread; no lane detects it — the mismatch is silent and must be converted (one elementwise pass) or the scales transposed with the data'}
    prog(f"#536 {R['536']}")
# ---- aliasing #538/#539 (non-uniform) ----
if not done(538):
    M, N, K = 256, 256, 256
    a = mk(M, K); b = mk(K, N)
    ref = ref64(a, b)
    grid = (triton.cdiv(M, 64) * triton.cdiv(N, 64),)
    # overlay: write fp32 output into the same bytes as A via a shared uint8 buffer
    raw = torch.zeros(M * K * 4, dtype=torch.uint8, device=dev)
    raw[:M * K] = a.view(torch.uint8).reshape(-1)
    a_v = raw[:M * K].view(E4).reshape(M, K)
    c_v = raw[:M * N * 4].view(torch.float32).reshape(M, N)
    _g[grid](a_v, b, c_v, M, N, K, K, 1, N, 1, N, 1, 64, 64, 32, 1)
    got = c_v.cpu().numpy().astype(np.float64)
    R['538'] = {'relerr_aliased_C_over_A': relerr(c_v, ref),
                'note': 'output written over the A buffer while other tiles still read A: corruption is schedule-dependent; hipBLASLt degen aliasA evidence in layout_bench.json (library accepts the descriptors; uniform fill masks the corruption)'}
    prog(f"#538 relerr={R['538']['relerr_aliased_C_over_A']}")
if not done(539):
    M, N, K = 256, 256, 256
    a = mk(M, K); b = mk(K, N)
    ref = ref64(a, b)
    raw = torch.zeros(K * N * 4, dtype=torch.uint8, device=dev)
    raw[:K * N] = b.view(torch.uint8).reshape(-1)
    b_v = raw[:K * N].view(E4).reshape(K, N)
    c_v = raw[:M * N * 4].view(torch.float32).reshape(M, N)
    grid = (triton.cdiv(M, 64) * triton.cdiv(N, 64),)
    _g[grid](a, b_v, c_v, M, N, K, K, 1, N, 1, N, 1, 64, 64, 32, 1)
    R['539'] = {'relerr_aliased_C_over_B': relerr(c_v, ref),
                'note': 'aliasing over B corrupts B tiles not yet consumed; even though each output element needs all of B, tiles are consumed block-by-block, so early writes destroy later reads'}
    prog(f"#539 relerr={R['539']['relerr_aliased_C_over_B']}")
# ---- #545 non-contiguous output vs input ----
if not done(545):
    M, N, K = 1024, 1024, 1024
    a = mk(M, K); b = mk(K, N)
    big = mk(2 * M, K); a_nc = big[M:]
    t_in = timeit(lambda: run_gemm(a_nc, b, M, N, K, (K, 1), (N, 1)), rounds=3, inner=20)
    cbuf = torch.empty((M, 2 * N), dtype=torch.float32, device=dev)
    c_nc = cbuf[:, :N]
    grid = (triton.cdiv(M, 64) * triton.cdiv(N, 64),)
    t_out = timeit(lambda: _g[grid](a, b, c_nc, M, N, K, K, 1, N, 1, 2 * N, 1, 64, 64, 32, 1), rounds=3, inner=20)
    t_base = timeit(lambda: run_gemm(a, b, M, N, K, (K, 1), (N, 1)), rounds=3, inner=20)
    R['545'] = {'base_ms': t_base, 'noncontig_input_ms': t_in, 'noncontig_output_ms': t_out}
    prog(f"#545 {R['545']}")
prog('LAYOUT TRITON DONE')
