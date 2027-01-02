#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 6, layout_torch2: conversion economics, chains, splits,
misc layout legs for the torch lane. Checkpointed per leg."""
import json, time
import numpy as np
import torch

t0 = time.time()
OUTD = os.path.expanduser('~/fp8-2000-run-out'); os.makedirs(OUTD, exist_ok=True)
OUT = f'{OUTD}/layout_torch2.json'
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
rng = np.random.default_rng(4410)
S1 = None
def s1():
    global S1
    if S1 is None: S1 = torch.tensor(1.0, device=dev)
    return S1
def mk(m, k, scale=0.05):
    return torch.tensor(rng.standard_normal((m, k)) * scale, dtype=torch.float64).to(E4).to(dev)
def smm(a, b, **kw):
    args = dict(scale_a=s1(), scale_b=s1(), out_dtype=torch.float32)
    args.update(kw)
    return torch._scaled_mm(a, b, **args)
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

# ---- #477/#478 output dtype timing ----
if not done(477):
    M, K, N = 2048, 4096, 2048
    a = mk(M, K); b = mk(N, K)
    res = {}
    for nm, odt in (('fp32', torch.float32), ('bf16', torch.bfloat16), ('fp16', torch.float16), ('fp8', E4)):
        res[nm] = timeit(lambda: smm(a, b.t(), out_dtype=odt), rounds=5, inner=10)
    R['477'] = {'out_dtype_ms': res}
    R['478'] = {'out_dtype_ms': res, 'note': 'same sweep read as the bf16-vs-fp32 question'}
    prog(f"#477 {res}")
# ---- #479 output scale API fact ----
if not done(479):
    sig = (torch._scaled_mm.__doc__ or '')[:400]
    R['479'] = {'scaled_mm_doc': sig, 'has_output_scale_param': ('scale_result' in sig or 'scale_d' in sig),
                'note': 'fp8 output is stored at implicit scale 1.0; error of that storage measured in the Triton job against an explicit-scale alternative'}
    prog(f"#479 sig={sig[:120]}")
# ---- #456 K-pad accuracy ----
if not done(456):
    M, N, K = 512, 512, 4095
    a = mk(M, K); b = mk(N, K)
    ref = a.float().cpu().numpy().astype(np.float64) @ b.float().cpu().numpy().astype(np.float64).T
    ap = torch.zeros((M, 4096), dtype=E4, device=dev); ap[:, :K] = a
    bp = torch.zeros((N, 4096), dtype=E4, device=dev); bp[:, :K] = b
    o = smm(ap, bp.t())
    native_err = None
    R['456'] = {'zero_padded_route_relerr_vs_fp64': relerr(o, ref),
                'note': 'torch lane cannot run K=4095 at all (K must be divisible by 16); zero-padding is the only torch route and its error is the ordinary fp32-accumulation error — padded zeros contribute exactly nothing (cf. #428). The raw hipBLASLt lane runs odd K natively (layout_bench odd cells).'}
    prog(f"#456 relerr={R['456']['zero_padded_route_relerr_vs_fp64']:.2e}")
# ---- transpose economics #469/#470/#524/#525/#526 ----
if not done(469):
    a = mk(2048, 4096)
    t_tr = timeit(lambda: a.t().contiguous(), rounds=5, inner=20)
    # per-call saving TN over NN from fp8bench picks at 2048x2048x4096: TN 0.210079 vs NN 0.248788 ms
    saving = 0.248788 - 0.210079
    R['469'] = {'transpose_ms_2048x4096': t_tr, 'per_call_saving_ms_TN_over_NN_bench': saving,
                'breakeven_calls': t_tr / saving}
    t_tr32 = timeit(lambda: a.float().t().contiguous().to(E4), rounds=5, inner=20)
    R['470'] = {'transpose_via_fp32_ms': t_tr32, 'transpose_direct_fp8_ms': t_tr,
                'breakeven_calls_via_fp32': t_tr32 / saving, 'breakeven_calls_direct': t_tr / saving}
    prog(f"#469 transpose={t_tr:.3f}ms breakeven={R['469']['breakeven_calls']:.2f} calls; #470 via fp32={t_tr32:.3f}ms")
if not done(524):
    shapes = [(256, 256), (256, 4096), (4096, 256), (1024, 1024), (64, 16384), (2048, 2048)]
    rows = []
    for (m, k) in shapes:
        x = mk(m, k)
        rows.append({'shape': [m, k], 'bytes': m * k, 'perimeter': 2 * (m + k),
                     'transpose_ms': timeit(lambda: x.t().contiguous(), rounds=5, inner=20)})
    import numpy as _np
    by = _np.array([r['bytes'] for r in rows], float); pm = _np.array([r['perimeter'] for r in rows], float)
    tt = _np.array([r['transpose_ms'] for r in rows])
    def r2(x, y):
        p = _np.polyfit(x, y, 1); pred = _np.polyval(p, x)
        return float(1 - _np.sum((y - pred) ** 2) / _np.sum((y - y.mean()) ** 2))
    R['524'] = {'rows': rows, 'fit_r2_vs_bytes': r2(by, tt), 'fit_r2_vs_perimeter': r2(pm, tt)}
    prog(f"#524 R2 bytes={R['524']['fit_r2_vs_bytes']:.3f} perimeter={R['524']['fit_r2_vs_perimeter']:.3f}")
if not done(525):
    x = mk(1024, 1024)
    d1 = x.t().contiguous()
    d2 = x.float().t().contiguous().to(E4)
    diff = int((d1.view(torch.uint8) != d2.view(torch.uint8)).sum())
    R['525'] = {'code_diffs_direct_vs_via_fp32': diff, 'of': int(x.numel())}
    prog(f"#525 diffs={diff}")
if not done(526):
    x = mk(4096, 4096)
    t_tr = timeit(lambda: x.t().contiguous(), rounds=5, inner=10)
    t_cp = timeit(lambda: x.clone(), rounds=5, inner=10)
    gbs = lambda ms: x.numel() / (ms / 1000) / 1e9
    R['526'] = {'transpose_ms': t_tr, 'copy_ms': t_cp, 'transpose_GBs': gbs(t_tr), 'copy_GBs': gbs(t_cp),
                'measured_copy_ceiling_GBs_note': 'copy at the same size is the practical bandwidth reference'}
    prog(f"#526 transpose {R['526']['transpose_GBs']:.0f} GB/s vs copy {R['526']['copy_GBs']:.0f} GB/s")
# ---- #471 convert once vs every step (chain of 4) ----
if not done(471):
    M, K, N = 1024, 1024, 1024
    a = mk(M, K); b = mk(N, K)
    def chain_convert_each():
        x = a
        for _ in range(4):
            y = smm(x, b.t().contiguous().t())                       # B layout round-trip every step
            x = y.to(E4).t().contiguous().t().contiguous()          # activation layout round-trip every step
        return x
    def chain_convert_once():
        x = a; bc = b.t().contiguous().t()                           # B layout settled once
        for _ in range(4):
            y = smm(x, bc); x = y.to(E4)
        return x
    R['471'] = {'convert_each_step_ms': timeit(chain_convert_each, rounds=3, inner=5),
                'convert_once_ms': timeit(chain_convert_once, rounds=3, inner=5)}
    prog(f"#471 {R['471']}")
# ---- #475 interleaved A/B buffer ----
if not done(475):
    M, K, N = 1024, 1024, 1024
    a = mk(M, K); b = mk(N, K)
    buf = torch.empty((2, M, K), dtype=E4, device=dev); buf[0] = a; buf[1] = b
    R['475'] = {'separate_ms': timeit(lambda: smm(a, b.t()), rounds=5, inner=10),
                'interleaved_ms': timeit(lambda: smm(buf[0], buf[1].t()), rounds=5, inner=10)}
    prog(f"#475 {R['475']}")
# ---- #476 interleaved scale buffer (strided scale view) ----
if not done(476):
    M, K, N = 256, 256, 256
    a = mk(M, K); b = mk(N, K)
    # scales interleaved with junk in one buffer: scale values at stride 8
    sbuf = torch.zeros(M * 8, dtype=torch.float32, device=dev)
    sv = torch.tensor(rng.uniform(0.5, 1.5, (M,)), dtype=torch.float32, device=dev)
    sbuf[::8] = sv
    sa_view = sbuf[::8].reshape(M, 1)
    sb = torch.tensor(rng.uniform(0.5, 1.5, (1, N)), dtype=torch.float32, device=dev)
    try:
        o = torch._scaled_mm(a, b.t(), scale_a=sa_view, scale_b=sb, out_dtype=torch.bfloat16)
        ref = (a.float().cpu().numpy().astype(np.float64) * sv.cpu().numpy()[:, None]) @ \
              (b.float().cpu().numpy().astype(np.float64) * sb.cpu().numpy().T).T
        R['476'] = {'accepted_strided_scale': True, 'relerr_incl_bf16': relerr(o.float(), ref)}
    except Exception as e:
        R['476'] = {'accepted_strided_scale': False, 'error': str(e)[:180]}
    prog(f"#476 {R['476']}")
# ---- splits #485/#486 ----
if not done(485):
    M, K, N = 2048, 4096, 2048
    a = mk(M, K); b = mk(N, K)
    R['485'] = {'one_call_ms': timeit(lambda: smm(a, b.t()), rounds=5, inner=10),
                'splitN_two_calls_ms': timeit(lambda: (smm(a, b[:1024].t()), smm(a, b[1024:].t())), rounds=5, inner=10)}
    R['486'] = {'one_call_ms': R['485']['one_call_ms'],
                'splitM_two_calls_ms': timeit(lambda: (smm(a[:1024], b.t()), smm(a[1024:], b.t())), rounds=5, inner=10)}
    prog(f"#485/#486 {R['485']} {R['486']}")
# ---- #490 alpha folding ----
if not done(490):
    M, K, N = 1024, 1024, 1024
    a = mk(M, K); b = mk(N, K)
    alpha = 3.7
    sa = torch.tensor(alpha, device=dev)
    o_fold = torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=s1(), out_dtype=torch.float32)
    o_post = smm(a, b.t()) * alpha
    R['490'] = {'max_abs_diff_fold_vs_post': float((o_fold - o_post).abs().max()),
                'fold_ms': timeit(lambda: torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=s1(), out_dtype=torch.float32), rounds=3, inner=10),
                'post_ms': timeit(lambda: smm(a, b.t()) * alpha, rounds=3, inner=10)}
    prog(f"#490 {R['490']}")
# ---- #493/#494 transposed output routes ----
if not done(494):
    M, K, N = 2048, 4096, 2048
    a = mk(M, K); b = mk(N, K)
    t_route1 = timeit(lambda: smm(a, b.t()).t().contiguous(), rounds=5, inner=10)          # GEMM then transpose
    t_route2 = timeit(lambda: smm(b, a.t()).t().contiguous(), rounds=5, inner=10)          # swapped GEMM gives C^T, then view fix
    o1 = smm(a, b.t()).t().contiguous(); o2 = smm(b, a.t())
    R['494'] = {'gemm_then_transpose_ms': t_route1, 'swapped_gemm_ms': t_route2,
                'routes_agree_max_abs': float((o1 - o2).abs().max())}
    R['493'] = {'note': 'torch _scaled_mm has no output-layout parameter and always returns row-major; a column-major output costs the extra transpose pass timed in #494 route 1',
                'extra_pass_ms_at_2048x2048x4096': t_route1 - timeit(lambda: smm(a, b.t()), rounds=5, inner=10)}
    prog(f"#494 {R['494']}")
# ---- #495 strided operand (stride-2 view) ----
if not done(495):
    M, K, N = 256, 256, 256
    packed = mk(M, K)
    buf = torch.zeros((M, 2 * K), dtype=E4, device=dev); buf[:, ::2] = packed
    view = buf[:, ::2]
    b = mk(N, K)
    ref = packed.float().cpu().numpy().astype(np.float64) @ b.float().cpu().numpy().astype(np.float64).T
    try:
        o = smm(view, b.t())
        R['495'] = {'accepted': True, 'relerr': relerr(o, ref),
                    'view_ms': timeit(lambda: smm(view, b.t()), rounds=3, inner=10),
                    'packed_ms': timeit(lambda: smm(packed, b.t()), rounds=3, inner=10)}
    except Exception as e:
        R['495'] = {'accepted': False, 'error': str(e)[:180]}
    prog(f"#495 {R['495']}")
# ---- #501 misdescribed transpose / #502 swapped roles / #503 large side ----
if not done(501):
    M, K, N = 256, 256, 256
    a = mk(M, K); b = mk(N, K)
    # store A's transpose but describe it as A: pass a.t() (a (K,M) col-major view) where (M,K) row-major is expected is a shape error;
    # the realistic misdescription: buffer holds A^T in row-major (i.e. tensor a_t_rm (K,M)); caller passes it as B-side...
    # Direct construction: hand the kernel a_t_rm as operand A of an (K x M)@(M x N) problem and compare against both readings.
    a_t_rm = a.t().contiguous()          # (K,M) row-major holding A^T
    c = mk(M, N)                          # (M,N) as B_nk? use TN form: operand2 (N2,K2) = c.t() (N,M)
    o = smm(a_t_rm, c.t())
    A = a.float().cpu().numpy().astype(np.float64); C = c.float().cpu().numpy().astype(np.float64)
    ref_as_described = a_t_rm.float().cpu().numpy().astype(np.float64) @ C.T   # what the kernel computes from the description
    ref_intended = A @ C.T                                                      # what the caller meant
    R['501'] = {'relerr_vs_as_described': relerr(o, ref_as_described), 'relerr_vs_intended': relerr(o, ref_intended),
                'note': 'the kernel computes exactly what the descriptors say: a transposed-stored operand yields the transposed-operand product, not garbage'}
    prog(f"#501 {R['501']}")
if not done(502):
    M, K, N = 2048, 4096, 2048
    a = mk(M, K); b = mk(N, K)
    t_dir = timeit(lambda: smm(a, b.t()), rounds=5, inner=10)
    t_swap = timeit(lambda: smm(b, a.t()).t().contiguous(), rounds=5, inner=10)
    o_dir = smm(a, b.t()); o_swap = smm(b, a.t()).t().contiguous()
    R['502'] = {'direct_ms': t_dir, 'swapped_ms': t_swap, 'max_abs_diff': float((o_dir - o_swap).abs().max())}
    prog(f"#502 {R['502']}")
if not done(503):
    a = mk(4096, 1024); b = mk(256, 1024)
    t_ab = timeit(lambda: smm(a, b.t()), rounds=5, inner=10)        # large as A: out 4096x256
    t_ba = timeit(lambda: smm(b, a.t()).t().contiguous(), rounds=5, inner=10)  # large as B (via swap+transpose)
    R['503'] = {'large_as_A_ms': t_ab, 'large_as_B_swapped_ms': t_ba}
    prog(f"#503 {R['503']}")
# ---- #508 page crossing / #509 pools / #550 address distance ----
if not done(508):
    M, K, N = 1024, 4096, 1024
    b = mk(N, K)
    big = torch.zeros(3 * 1024 * 1024 + M * K, dtype=torch.uint8, device=dev)
    a_src = mk(M, K).view(torch.uint8).reshape(-1)
    def place(off):
        big[off:off + M * K] = a_src
        return big[off:off + M * K].view(E4).reshape(M, K)
    a_in = place(0)
    a_cross = place(2 * 1024 * 1024 - 1024)   # starts just before a 2MB boundary, crosses it
    R['508'] = {'contained_ms': timeit(lambda: smm(a_in, b.t()), rounds=5, inner=10),
                'crossing_ms': timeit(lambda: smm(a_cross, b.t()), rounds=5, inner=10),
                'caveat': 'GPU virtual addressing/THP state is not directly observable from torch; offsets are within one device allocation'}
    prog(f"#508 {R['508']}")
if not done(509):
    M, K, N = 1024, 1024, 1024
    a = mk(M, K); b = mk(N, K)
    pool = torch.empty((2, M, K), dtype=E4, device=dev); pool[0] = a; pool[1] = b
    R['509'] = {'separate_ms': timeit(lambda: smm(a, b.t()), rounds=5, inner=10),
                'same_pool_ms': timeit(lambda: smm(pool[0], pool[1].t()), rounds=5, inner=10)}
    prog(f"#509 {R['509']}")
if not done(550):
    M, K, N = 1024, 1024, 1024
    a_src = mk(M, K)
    res = {}
    for dist in (0, 1, 16, 256):
        big = torch.zeros((M * K) + dist * 1024 * 1024 + M * K, dtype=torch.uint8, device=dev)
        big[:M * K] = a_src.view(torch.uint8).reshape(-1)
        off = M * K + dist * 1024 * 1024
        big[off:off + M * K] = a_src.view(torch.uint8).reshape(-1)
        av = big[:M * K].view(E4).reshape(M, K); bv = big[off:off + M * K].view(E4).reshape(M, K)
        res[f'dist={dist}MB'] = timeit(lambda: smm(av, bv.t()), rounds=3, inner=10)
    R['550'] = res
    prog(f"#550 {res}")
# ---- #510 Fortran order ----
if not done(510):
    M, K, N = 256, 256, 256
    x = rng.standard_normal((M, K)) * 0.05
    xf = np.asfortranarray(x)
    t_f = torch.tensor(xf).to(E4).to(dev)
    b = mk(N, K)
    B = b.float().cpu().numpy().astype(np.float64)
    res = {'torch_tensor_strides_from_fortran': list(torch.tensor(xf).stride())}
    try:
        o = smm(t_f, b.t())
        res['direct_call'] = {'accepted': True, 'relerr_vs_normal_ref': relerr(o, x.astype(np.float64) @ B.T)}
    except Exception as e:
        res['direct_call'] = {'accepted': False, 'error': str(e)[:140]}
    # the caller's usual "fix" — transpose the view — silently changes the math to x^T
    o2 = smm(t_f.t().contiguous(), b.t())
    res['after_t_fix'] = {'relerr_vs_normal_ref': relerr(o2, x.astype(np.float64) @ B.T),
                          'relerr_vs_transposed_ref': relerr(o2, x.T.astype(np.float64) @ B.T)}
    res['note'] = 'torch.tensor() preserves F-order strides (it does not normalise to C-order); the FP8 lane rejects the tensor outright, and the natural .t() fix makes the GEMM compute with the transposed matrix'
    R['510'] = res
    prog(f"#510 {R['510']}")
# ---- grouped #520/#521 ----
if not done(520):
    M, K, N, G = 256, 256, 256, 8
    pairs = [(mk(M, K), mk(N, K)) for _ in range(G)]
    bufA = torch.stack([p[0] for p in pairs]); bufB = torch.stack([p[1] for p in pairs])
    def separate():
        for a, b in pairs: smm(a, b.t())
    def grouped():
        for i in range(G): smm(bufA[i], bufB[i].t())
    R['520'] = {'separate_ms': timeit(separate, rounds=3, inner=10), 'grouped_one_buffer_ms': timeit(grouped, rounds=3, inner=10)}
    # shared-B grouping vs shared-A grouping
    b_shared = mk(N, K); a_shared = mk(M, K)
    many_a = [mk(M, K) for _ in range(G)]; many_b = [mk(N, K) for _ in range(G)]
    R['521'] = {'sharedB_ms': timeit(lambda: [smm(x, b_shared.t()) for x in many_a], rounds=3, inner=10),
                'sharedA_ms': timeit(lambda: [smm(a_shared, x.t()) for x in many_b], rounds=3, inner=10)}
    prog(f"#520 {R['520']} #521 {R['521']}")
# ---- #522/#523 reuse / resident transpose ----
if not done(522):
    M, K, N = 1024, 1024, 1024
    x = mk(M, K); b = mk(N, K)
    xt_rm = x.t().contiguous()                                                   # X^T materialised row-major
    t1 = timeit(lambda: smm(x, b.t()), rounds=3, inner=10)                       # X as A
    t_conv = timeit(lambda: x.t().contiguous(), rounds=3, inner=10)              # the conversion X^T-as-A requires
    t2 = timeit(lambda: smm(x.t().contiguous(), b.t()), rounds=3, inner=10)      # X^T as A, converting every call
    t2r = timeit(lambda: smm(xt_rm, b.t()), rounds=3, inner=10)                  # X^T as A, resident transpose
    R['522'] = {'as_A_ms': t1, 'conversion_ms': t_conv, 'as_AT_with_conversion_ms': t2, 'as_AT_resident_ms': t2r,
                'note': 'X serving as B-side of a TN GEMM needs no conversion at all (mat2 is a transposed view); the conversion cost appears when X^T must serve as the A operand'}
    prog(f"#522 {R['522']}")
if not done(523):
    M, K, N = 1024, 1024, 1024
    x = mk(M, K); b = mk(N, K)
    xt = x.t().contiguous()
    def on_demand():
        for i in range(20):
            if i % 2: smm(x.t().contiguous(), b.t())   # X^T as A, materialised on demand
            else: smm(x, b.t())
    def resident():
        for i in range(20):
            if i % 2: smm(xt, b.t())                   # X^T as A, resident copy
            else: smm(x, b.t())
    R['523'] = {'convert_on_demand_20_calls_ms': timeit(on_demand, rounds=3, inner=3),
                'resident_both_20_calls_ms': timeit(resident, rounds=3, inner=3)}
    prog(f"#523 {R['523']}")
# ---- #529 row permutation ----
if not done(529):
    M, K, N = 1024, 1024, 1024
    a = mk(M, K); b = mk(N, K)
    perm = torch.randperm(M, device=dev)
    o_ref = smm(a, b.t())
    o_perm = smm(a[perm], b.t())
    R['529'] = {'bitwise_permuted_match': bool(torch.equal(o_perm, o_ref[perm])),
                'permute_then_gemm_ms': timeit(lambda: smm(a[perm], b.t()), rounds=3, inner=10),
                'gemm_then_permute_ms': timeit(lambda: smm(a, b.t())[perm], rounds=3, inner=10)}
    prog(f"#529 {R['529']}")
# ---- #531 zero-tile share, dense lane ----
if not done(531):
    M, K, N = 1024, 1024, 1024
    b = mk(N, K)
    res = {}
    for share in (0, 50, 90):
        x = mk(M, K)
        if share:
            mask = torch.rand((M // 64, K // 64), device=dev) < (share / 100)
            xm = mask.repeat_interleave(64, 0).repeat_interleave(64, 1)
            xu = x.view(torch.uint8)
            xu.masked_fill_(xm, 0)
            x = xu.view(E4)
        res[f'zero_tiles={share}%'] = timeit(lambda: smm(x, b.t()), rounds=5, inner=10)
    R['531'] = res
    prog(f"#531 {res}")
# ---- #540/#541/#542/#543/#544 views and contiguity ----
if not done(540):
    M, K, N = 1024, 1024, 1024
    big = mk(2 * M, 2 * K)
    sub = big[100:100 + M, 200:200 + K]
    ext = sub.contiguous()
    b = mk(N, K)
    try:
        R['540'] = {'accepted': True, 'view_ms': timeit(lambda: smm(sub, b.t()), rounds=3, inner=10),
                    'extracted_ms': timeit(lambda: smm(ext, b.t()), rounds=3, inner=10),
                    'relerr': relerr(smm(sub, b.t()), ext.float().cpu().numpy().astype(np.float64) @ b.float().cpu().numpy().astype(np.float64).T)}
    except Exception as e:
        R['540'] = {'accepted': False, 'error': str(e)[:180]}
    prog(f"#540 {R['540']}")
if not done(541):
    M, K, N = 256, 256, 256
    x = mk(K, K)
    diag = torch.as_strided(x, (K,), (K + 1,))
    # a strided diagonal is not a 2D GEMM operand; the dense A built from it is the only lane input.
    # instead: A_dense from diag, and a banded A via as_strided rows
    A_dense = torch.diag(diag).to(E4)
    b = mk(N, K)
    ref = A_dense.float().cpu().numpy().astype(np.float64) @ b.float().cpu().numpy().astype(np.float64).T
    o = smm(A_dense, b.t())
    R['541'] = {'dense_path_relerr': relerr(o, ref), 'dense_ms': timeit(lambda: smm(A_dense, b.t()), rounds=3, inner=10),
                'packed_diag_ms': timeit(lambda: diag.float() * b.float().sum(dim=1), rounds=3, inner=10),
                'note': 'a strided diagonal is not a 2D operand any lane accepts; the dense path charges full dense cost for a matrix that is 99.6% zeros'}
    prog(f"#541 {R['541']}")
if not done(542):
    M, K, N = 256, 256, 256
    a = mk(M, K); b = mk(N, K)
    a_cm = a.t().contiguous().t(); b_cm = b.t().contiguous().t()
    try:
        o = smm(a_cm, b_cm)
        R['542'] = {'accepted': True}
    except Exception as e:
        R['542'] = {'accepted': False, 'error': str(e)[:180],
                    'note': 'both-col-major is rejected by the torch lane (see #445 matrix); reversing storage order does not transpose the result, it errors'}
    prog(f"#542 {R['542']}")
if not done(543):
    M, K, N = 1024, 1024, 1024
    big = mk(2 * M, K); a_nc = big[M:]
    a_c = a_nc.contiguous()
    bigb = mk(N, 2 * K); b_nc = bigb[:, :K]
    b_c = b_nc.contiguous()
    R['543'] = {'both_contig_ms': timeit(lambda: smm(a_c, b_c.t()), rounds=3, inner=10),
                'A_noncontig_ms': timeit(lambda: smm(a_nc, b_c.t()), rounds=3, inner=10),
                'B_noncontig_ms': timeit(lambda: smm(a_c, b_nc.t()), rounds=3, inner=10)}
    t_copy_a = timeit(lambda: a_nc.contiguous(), rounds=3, inner=10)
    t_copy_b = timeit(lambda: b_nc.contiguous(), rounds=3, inner=10)
    R['544'] = {'copy_A_ms': t_copy_a, 'copy_B_ms': t_copy_b,
                'per_call_penalty_A_ms': R['543']['A_noncontig_ms'] - R['543']['both_contig_ms'],
                'per_call_penalty_B_ms': R['543']['B_noncontig_ms'] - R['543']['both_contig_ms'],
                'note': 'break-even reuse = copy cost / per-call penalty, computed in the verdict'}
    prog(f"#543 {R['543']} #544 copyA={t_copy_a:.3f} copyB={t_copy_b:.3f}")
# ---- #548 host memory ----
if not done(548):
    M, K, N = 256, 256, 256
    a_pin = torch.tensor(rng.standard_normal((M, K)) * 0.05, dtype=torch.float64).to(E4).pin_memory()
    b = mk(N, K)
    try:
        o = torch._scaled_mm(a_pin, b.t(), scale_a=s1(), scale_b=s1(), out_dtype=torch.float32)
        R['548'] = {'accepted_host_tensor': True}
    except Exception as e:
        R['548'] = {'accepted_host_tensor': False, 'error': str(e)[:200],
                    'note': 'no lane runs on host memory; the copy-inclusive route is the only route'}
    prog(f"#548 {R['548']}")
prog('LAYOUT TORCH2 DONE')
