#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 6, layout_torch1: torch-lane LAYOUT legs — accept matrix,
scale layouts, alignment, profiler copies. Checkpointed per leg."""
import json, time
import numpy as np
import torch

t0 = time.time()
OUTD = os.path.expanduser('~/fp8-2000-run-out'); os.makedirs(OUTD, exist_ok=True)
OUT = f'{OUTD}/layout_torch1.json'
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
rng = np.random.default_rng(441)

def mk(m, k, scale=0.05):
    return torch.tensor(rng.standard_normal((m, k)) * scale, dtype=torch.float64).to(E4)
def smm(a, b, **kw):
    args = dict(scale_a=torch.tensor(1.0, device=dev), scale_b=torch.tensor(1.0, device=dev), out_dtype=torch.float32)
    args.update(kw)
    return torch._scaled_mm(a.to(dev), b.to(dev), **args)
def ref64(a, b):
    return a.float().cpu().numpy().astype(np.float64) @ b.float().cpu().numpy().astype(np.float64)
def relerr(o, ref):
    o = o.cpu().numpy().astype(np.float64)
    return float(np.sqrt(np.mean((o - ref) ** 2)) / (np.sqrt(np.mean(ref ** 2)) + 1e-30))
def timeit(fn, rounds=5, inner=20):
    ts = []
    for _ in range(rounds):
        torch.cuda.synchronize(); s = time.perf_counter()
        for _ in range(inner): fn()
        torch.cuda.synchronize(); ts.append((time.perf_counter() - s) / inner * 1000)
    return float(np.median(ts))

# ---- accept matrix #445/#511 ----
if not done(445):
    M, K, N = 128, 128, 128
    a = mk(M, K); b = mk(N, K)          # logical TN operands: A (M,K) row-major, B (N,K) row-major
    ref = ref64(a, b.t().contiguous())
    combos = {}
    trials = {
        'A row-major, B col-major (TN canonical)': (a, b.t()),
        'A row-major, B row-major (NN request)': (a, b),
        'A col-major, B col-major': (a.t().contiguous().t(), b.t()),
        'A col-major, B row-major': (a.t().contiguous().t(), b),
    }
    for nm, (x, y) in trials.items():
        try:
            o = smm(x.contiguous() if nm.startswith('A row') and 'B row' in nm else x, y)
            combos[nm] = {'accepted': True, 'relerr_vs_TN_ref': relerr(o, ref)}
        except Exception as e:
            combos[nm] = {'accepted': False, 'error': str(e)[:160]}
    R['445'] = combos
    R['511'] = {'matrix': combos, 'note': 'same accept matrix read as the strictness verdict'}
    prog(f"#445 { {k: v['accepted'] for k, v in combos.items()} }")

# ---- RowWise scales #448/#449/#450/#451/#499/#500 ----
# NOTE: first pass (fp32 out) failed every RowWise trial; the #450 crash exposed
# why: "hipblaslt rowwise _scaled_mm only supports BFloat16 output". Retry with
# bf16 output for the RowWise trials.
if '448c' not in R:
    M, K, N = 256, 256, 256
    a = mk(M, K); b = mk(N, K)
    sa = torch.tensor(rng.uniform(0.5, 1.5, (M, 1)), dtype=torch.float32)
    sb = torch.tensor(rng.uniform(0.5, 1.5, (1, N)), dtype=torch.float32)
    ref = (a.float().cpu().numpy().astype(np.float64) * sa.numpy()) @ (b.float().cpu().numpy().astype(np.float64) * sb.numpy()).T
    res = {'fp32_out_attempt': 'all RowWise trials rejected with fp32 output: hipblaslt rowwise _scaled_mm only supports BFloat16 output',
           'attribution_fix': 'the first bf16-out pass recorded "Got unsupported ScalarType BFloat16" for two trials — that error came from numpy .numpy() on the bf16 OUTPUT inside relerr(), not from _scaled_mm; the GEMM had succeeded. Fixed by converting through float() first.'}
    try:
        o = torch._scaled_mm(a.to(dev), b.to(dev).t(), scale_a=sa.to(dev), scale_b=sb.to(dev), out_dtype=torch.bfloat16)
        res['rowwise_both_bf16out'] = {'accepted': True, 'relerr_incl_bf16_out_rounding': relerr(o.float(), ref)}
    except Exception as e:
        res['rowwise_both_bf16out'] = {'accepted': False, 'error': str(e)[:200]}
    a_cm = a.t().contiguous().t()   # shape (M,K), column-major strides
    try:
        o = torch._scaled_mm(a_cm.to(dev), b.to(dev).t(), scale_a=sa.to(dev), scale_b=sb.to(dev), out_dtype=torch.bfloat16)
        res['rowwise_A_colmajor_storage'] = {'accepted': True, 'relerr_incl_bf16_out_rounding': relerr(o.float(), ref)}
    except Exception as e:
        res['rowwise_A_colmajor_storage'] = {'accepted': False, 'error': str(e)[:200]}
    for nm, kw in (('sa_only_rowwise', dict(scale_a=sa.to(dev), scale_b=torch.tensor(1.0, device=dev))),
                   ('sb_only_rowwise', dict(scale_a=torch.tensor(1.0, device=dev), scale_b=sb.to(dev)))):
        try:
            o = torch._scaled_mm(a.to(dev), b.to(dev).t(), out_dtype=torch.bfloat16, **kw)
            res[nm] = {'accepted': True}
        except Exception as e:
            res[nm] = {'accepted': False, 'error': str(e)[:160]}
    try:
        o = torch._scaled_mm(a.to(dev), b.to(dev).t(), scale_a=sa.to(dev).to(torch.bfloat16), scale_b=sb.to(dev).to(torch.bfloat16), out_dtype=torch.bfloat16)
        res['rowwise_bf16_scales'] = {'accepted': True, 'relerr_incl_bf16_out_rounding': relerr(o.float(), ref)}
    except Exception as e:
        res['rowwise_bf16_scales'] = {'accepted': False, 'error': str(e)[:160]}
    try:
        o = torch._scaled_mm(a.to(dev), b.to(dev).t(), scale_a=torch.tensor(1.0, device=dev, dtype=torch.bfloat16),
                             scale_b=torch.tensor(1.0, device=dev, dtype=torch.bfloat16), out_dtype=torch.float32)
        res['tensorwise_bf16_scales'] = {'accepted': True}
    except Exception as e:
        res['tensorwise_bf16_scales'] = {'accepted': False, 'error': str(e)[:160]}
    try:
        sk = torch.tensor(rng.uniform(0.5, 1.5, (1, K)), dtype=torch.float32)
        o = torch._scaled_mm(a.to(dev), b.to(dev).t(), scale_a=sk.to(dev), scale_b=sb.to(dev), out_dtype=torch.bfloat16)
        res['kblock_scale_a'] = {'accepted': True}
    except Exception as e:
        res['kblock_scale_a'] = {'accepted': False, 'error': str(e)[:160]}
    sa_pad = torch.zeros((M + 64, 1), dtype=torch.float32); sa_pad[:M] = sa
    try:
        o = torch._scaled_mm(a.to(dev), b.to(dev).t(), scale_a=sa_pad[:M].to(dev), scale_b=sb.to(dev), out_dtype=torch.bfloat16)
        res['padded_scale_view'] = {'accepted': True, 'relerr_incl_bf16_out_rounding': relerr(o.float(), ref)}
    except Exception as e:
        res['padded_scale_view'] = {'accepted': False, 'error': str(e)[:160]}
    R['448'] = res; R['448c'] = True
    prog(f"#448c { {k: v.get('accepted') for k, v in res.items() if isinstance(v, dict)} }")

# ---- #450 scale-layout timing (TensorWise vs RowWise) ----
if not done(450):
    M, K, N = 2048, 4096, 2048
    a = mk(M, K); b = mk(N, K)
    sa = torch.tensor(rng.uniform(0.5, 1.5, (M, 1)), dtype=torch.float32, device=dev)
    sb = torch.tensor(rng.uniform(0.5, 1.5, (1, N)), dtype=torch.float32, device=dev)
    s1 = torch.tensor(1.0, device=dev)
    t_tw = timeit(lambda: torch._scaled_mm(a.to(dev), b.to(dev).t(), scale_a=s1, scale_b=s1, out_dtype=torch.float32))
    t_rw = timeit(lambda: torch._scaled_mm(a.to(dev), b.to(dev).t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16))
    R['450'] = {'tensorwise_fp32out_ms': t_tw, 'rowwise_bf16out_ms': t_rw, 'ratio_rw_over_tw': t_rw / t_tw,
                'note': 'RowWise forces bf16 output on this stack (hipBLASLt restriction exposed by the fp32-out rejection), so the comparison crosses output types as well as scale layouts'}
    prog(f"#450 TW={t_tw:.3f}ms RW={t_rw:.3f}ms")

# ---- alignment #457/#458/#459/#461 ----
def offset_view(base_elems, off, shape):
    buf = torch.zeros(base_elems, dtype=torch.uint8, device=dev)
    v = buf[off:off + int(np.prod(shape))].view(E4).reshape(shape)
    return v
if not done(457):
    M, K, N = 1024, 1024, 1024
    a0 = mk(M, K); b0 = mk(N, K)
    ref = ref64(a0, b0.t().contiguous())
    res = {}
    for off in (0, 1, 2, 4, 8, 16):
        buf = torch.zeros(M * K + 32, dtype=torch.uint8, device=dev)
        buf[off:off + M * K] = a0.cpu().view(torch.uint8).reshape(-1).to(dev)
        av = buf[off:off + M * K].view(E4).reshape(M, K)
        try:
            o = torch._scaled_mm(av, b0.to(dev).t(), scale_a=torch.tensor(1.0, device=dev),
                                 scale_b=torch.tensor(1.0, device=dev), out_dtype=torch.float32)
            ms = timeit(lambda: torch._scaled_mm(av, b0.to(dev).t(), scale_a=torch.tensor(1.0, device=dev),
                                                 scale_b=torch.tensor(1.0, device=dev), out_dtype=torch.float32), rounds=3, inner=10)
            res[f'off={off}'] = {'accepted': True, 'relerr': relerr(o, ref), 'ms': ms}
        except Exception as e:
            res[f'off={off}'] = {'accepted': False, 'error': str(e)[:140]}
        prog(f"#457 off={off} -> {res[f'off={off}'].get('accepted')} ms={res[f'off={off}'].get('ms')}")
    R['457'] = res
if not done(458):
    M, K, N = 2048, 4096, 2048
    b0 = mk(N, K)
    res = {}
    base = mk(M, K).cpu().view(torch.uint8).reshape(-1)
    for off in (0, 16, 32, 64, 256):
        buf = torch.zeros(M * K + 512, dtype=torch.uint8, device=dev)
        buf[off:off + M * K] = base.to(dev)
        av = buf[off:off + M * K].view(E4).reshape(M, K)
        res[f'off={off}'] = timeit(lambda: torch._scaled_mm(av, b0.to(dev).t(), scale_a=torch.tensor(1.0, device=dev),
                                                            scale_b=torch.tensor(1.0, device=dev), out_dtype=torch.float32), rounds=5, inner=10)
        prog(f"#458 off={off} ms={res[f'off={off}']:.3f}")
    R['458'] = res; R['459'] = {'alignment_sweep': res, 'note': 'same sweep read as the 256B-unlock question'}
if not done(461):
    M, K, N = 1024, 1024, 1024
    a = mk(M, K); b = mk(N, K)
    sbuf = torch.zeros(1026, dtype=torch.float32, device=dev); sbuf[1] = 1.0
    s_off = sbuf[1:2].reshape(())
    s_al = torch.tensor(1.0, device=dev)
    try:
        t_off = timeit(lambda: torch._scaled_mm(a.to(dev), b.to(dev).t(), scale_a=s_off, scale_b=s_al, out_dtype=torch.float32), rounds=3, inner=10)
        t_al = timeit(lambda: torch._scaled_mm(a.to(dev), b.to(dev).t(), scale_a=s_al, scale_b=s_al, out_dtype=torch.float32), rounds=3, inner=10)
        R['461'] = {'accepted_offset_scale': True, 'ms_offset4B': t_off, 'ms_aligned': t_al}
    except Exception as e:
        R['461'] = {'accepted_offset_scale': False, 'error': str(e)[:160]}
    prog(f"#461 {R['461']}")

# ---- profiler copies #466/#467/#468/#540 ----
def profile_copies(fn):
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn(); torch.cuda.synchronize()
    evs = {}
    for e in prof.key_averages():
        evs[e.key] = {'count': e.count, 'cuda_us': float(e.device_time_total)}
    copies = {k: v for k, v in evs.items() if 'copy' in k.lower() or 'memcpy' in k.lower()}
    return evs, copies
if not done(466):
    M, K, N = 1024, 1024, 1024
    big = mk(2 * M, K); a_slice = big[M:]
    a_cont = a_slice.contiguous()
    b = mk(N, K)
    ref = ref64(a_cont, b.t().contiguous())
    evs_s, cp_s = profile_copies(lambda: smm(a_slice, b.t()))
    evs_c, cp_c = profile_copies(lambda: smm(a_cont, b.t()))
    o = smm(a_slice, b.t())
    R['466'] = {'slice_copies': cp_s, 'contig_copies': cp_c, 'slice_relerr': relerr(o, ref),
                'slice_ms': timeit(lambda: smm(a_slice, b.t()), rounds=3, inner=10),
                'contig_ms': timeit(lambda: smm(a_cont, b.t()), rounds=3, inner=10)}
    prog(f"#466 copies slice={list(cp_s)} contig={list(cp_c)}")
if not done(467):
    M, K, N = 1024, 1024, 1024
    a = mk(M, K)
    bigb = mk(N, 2 * K); b_slice = bigb[:, :K]     # column slice of B (N,2K) -> (N,K) strided
    b_cont = b_slice.contiguous()
    ref = ref64(a, b_cont.t().contiguous())
    try:
        evs_s, cp_s = profile_copies(lambda: smm(a, b_slice.t()))
        o = smm(a, b_slice.t())
        R['467'] = {'slice_copies': cp_s, 'slice_relerr': relerr(o, ref),
                    'slice_ms': timeit(lambda: smm(a, b_slice.t()), rounds=3, inner=10),
                    'contig_ms': timeit(lambda: smm(a, b_cont.t()), rounds=3, inner=10)}
    except Exception as e:
        R['467'] = {'error': str(e)[:200]}
    prog(f"#467 {R['467']}")
if not done(468):
    M, K, N = 1024, 1024, 1024
    a = mk(M, K); b = mk(N, K)
    evs_v, cp_v = profile_copies(lambda: smm(a, b.t()))
    R['468'] = {'view_copies': cp_v, 'events': {k: v for k, v in evs_v.items() if 'scaled' in k.lower() or 'gemm' in k.lower() or 'blas' in k.lower()}}
    prog(f"#468 view copies={list(cp_v)} gemm events={list(R['468']['events'])}")
prog('LAYOUT TORCH1 DONE')
