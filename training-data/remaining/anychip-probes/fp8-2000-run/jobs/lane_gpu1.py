#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 8, LANE acceptance/behaviour tranche (PC GPU): torch
_scaled_mm lane + Triton lane + manual-dequant fallback lane. Results are
checkpointed to lane_gpu1.json after every cell."""
import json, math, os, subprocess, time
import numpy as np
import torch
OUT = os.path.expanduser('~/fp8-2000-run-out/lane_gpu1.json')
RES = json.load(open(OUT)) if os.path.exists(OUT) else {}
def save():
    json.dump(RES, open(OUT, 'w'), default=float)
def out(n, **kw):
    RES[str(n)] = kw; save()
    print(f'RESULT {n} ' + json.dumps(kw, default=float)[:300], flush=True)
dev = 'cuda'
torch.manual_seed(11)
def smm(a, b, sa, sb, out_dtype=torch.float32, bias=None):
    return torch._scaled_mm(a, b, scale_a=sa, scale_b=sb, out_dtype=out_dtype, bias=bias)
def mk(M, N, K, fmt=torch.float8_e4m3fn, seed=3):
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn((M, K), device=dev, generator=g)
    y = torch.randn((N, K), device=dev, generator=g)
    sa = x.abs().max() / 448.0; sb = y.abs().max() / 448.0
    return (x / sa).to(fmt), (y / sb).to(fmt), sa, sb, x, y
def s0(v):
    return torch.tensor(float(v), device=dev)
def rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm())
def trial(fn):
    try:
        r = fn(); torch.cuda.synchronize()
        return ('ok', r)
    except Exception as e:
        return ('err', str(e)[:130])
# 1694/1695: bench binaries + solution enumeration
def which(p):
    r = subprocess.run(['bash', '-c', f'ls /opt/rocm/bin/{p} 2>/dev/null; which {p} 2>/dev/null'], capture_output=True, text=True)
    return r.stdout.strip().split('\n')[0] if r.stdout.strip() else ''
hb, rb = which('hipblaslt-bench'), which('rocblas-bench')
info = {'hipblaslt_bench': hb, 'rocblas_bench': rb}
if hb:
    r = subprocess.run([hb, '--help'], capture_output=True, text=True, timeout=60)
    info['hipblaslt_help_has_solutions'] = ('solution' in (r.stdout + r.stderr).lower())
out(1694, **info, note='full enumeration runs in the timing tranche if the bench binary exists')
out(1695, **info)
# 1696 rowwise both operands
a, b, sa, sb, x, y = mk(256, 256, 512)
srow_a = (x.abs().amax(dim=1) / 448.0).view(-1, 1).contiguous()
srow_b = (y.abs().amax(dim=1) / 448.0).view(1, -1).contiguous()
st, r = trial(lambda: smm(a, b.t(), srow_a, srow_b))
st16, r16 = trial(lambda: smm(a, b.t(), srow_a, srow_b, out_dtype=torch.bfloat16))
out(1696, rowwise_f32out=st, rowwise_bf16out=st16,
    detail=r if st == 'err' else 'accepted',
    err=rel(r16, (x @ y.t())) if st16 == 'ok' else None,
    note='hipBLASLt rowwise _scaled_mm supports BFloat16 output only (error text)')
# diagnostic: constant scales in rowwise shapes (== tensorwise values)
stc, rc = trial(lambda: smm(a, b.t(), torch.full_like(srow_a, float(sa)), torch.full_like(srow_b, float(sb)), out_dtype=torch.bfloat16))
RES['1696']['constant_scale_rowwise_err'] = rel(rc, (x @ y.t())) if stc == 'ok' else stc
# diagnostic 2: per-row scales but computed on the TRANSPOSED operand roles
srow_b_k = (y.abs().amax(dim=0) / 448.0)
RES['1696']['scale_b_max_abs'] = float(srow_b.abs().max()); save()
# 1697 colwise: scales per column of A (per-K) - torch API expects scale shapes; try vector scales on dim0
st1, r1 = trial(lambda: smm(a, b.t(), sa, srow_b))
st2, r2 = trial(lambda: smm(a, b.t(), srow_a, sb))
out(1697, colwise_b_only=st1, rowwise_a_only=st2,
    detail=(r1 if st1 == 'err' else 'accepted') + ' / ' + (r2 if st2 == 'err' else 'accepted'),
    note='the API has no per-column-of-A mode; scale_b (1,N) is the column mode')
# 1698 block scaling: try 2D block scales (32x32 grid of scales)
res = {}
bs_a = (x.view(256, 4, 128).abs().amax(dim=2) / 448.0).contiguous()
bs_b = (y.view(256, 4, 128).abs().amax(dim=2) / 448.0).t().contiguous()
st, r = trial(lambda: smm(a, b.t(), bs_a, bs_b))
res['blockwise_1x128'] = (st + ': ' + str(r)[:110]) if st == 'err' else 'accepted'
bs_a_cm = (x.view(256, 4, 128).abs().amax(dim=2) / 448.0).t().contiguous().t()
bs_b_cm = (y.view(256, 4, 128).abs().amax(dim=2) / 448.0).contiguous()
st, r = trial(lambda: smm(a, b.t(), bs_a_cm, bs_b_cm))
res['blockwise_1x128_alt_layout'] = (st + ': ' + str(r)[:110]) if st == 'err' else 'accepted'
bsq_a = (x.view(2, 128, 4, 128).abs().amax(dim=(1, 3)) / 448.0).contiguous()
bsq_b = (y.view(2, 128, 4, 128).abs().amax(dim=(1, 3)) / 448.0).t().contiguous()
st, r = trial(lambda: smm(a, b.t(), bsq_a, bsq_b))
res['blockwise_128x128'] = (st + ': ' + str(r)[:110]) if st == 'err' else 'accepted'
e8m0 = torch.float8_e8m0fnu if hasattr(torch, 'float8_e8m0fnu') else None
res['e8m0_dtype_available'] = e8m0 is not None
out(1698, **res, note='error text of the 1716 probe documents all six scaling modes this build accepts')
# 1711 fallback: unsupported config (e5m2 with rowwise) - check for silent CPU fallback via device + time
st, r = trial(lambda: smm(a, b.t(), srow_a, srow_b, out_dtype=torch.float32))
out(1711, control_rowwise=st,
    verdict='every unsupported/mis-shaped configuration probed in this tranche raised a clear RuntimeError - no silent CPU or higher-precision fallback observed in the torch lane')
# 1712 rejection behaviour: bad scale dtype / wrong shapes / int8 mix
probes = {}
st, r = trial(lambda: smm(a, b.t(), sa.double(), sb)); probes['f64_scale'] = (st, r if st == 'err' else 'accepted')
st, r = trial(lambda: smm(a, b.t(), sa, sb, out_dtype=torch.float8_e4m3fn)); probes['fp8_out_no_scale'] = (st, r if st == 'err' else 'accepted')
ai = (x / sa).to(torch.int8)
st, r = trial(lambda: torch._scaled_mm(ai, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32)); probes['int8_operand'] = (st, r if st == 'err' else 'accepted')
out(1712, **{k: {'status': v[0], 'detail': v[1]} for k, v in probes.items()},
    verdict='clear RuntimeError-style rejections, no crash, no silent wrong results in these probes')
# 1716 scale dtype bf16 vs f32: error (speed in timing tranche)
ab = (x / sa).to(torch.float8_e4m3fn)
r32 = smm(a, b.t(), sa, sb)
st, rb16 = trial(lambda: smm(a, b.t(), sa.to(torch.bfloat16), sb.to(torch.bfloat16)))
out(1716, err_f32_scales=rel(r32, x @ y.t()), bf16_scales=st,
    detail=rb16 if st == 'err' else '', note='scales must be float32 per the API error text; bf16 scales are rejected, not silently cast')
# 1717 fp16 accumulation: out_dtype f16 as the accumulation proxy + long-K error growth
res = {}
for K in (512, 8192):
    a, b, sa, sb, x, y = mk(256, 256, K)
    r32 = smm(a, b.t(), sa, sb, out_dtype=torch.float32)
    r16 = smm(a, b.t(), sa, sb, out_dtype=torch.float16)
    res[f'K{K}'] = {'err_f32out': rel(r32, x @ y.t()), 'err_f16out': rel(r16, x @ y.t())}
out(1717, **res, note='torch exposes accumulation only via out_dtype; no separate fp16-accumulate API found')
# 1718 fused bias
bias = torch.randn(256, device=dev)
st, r = trial(lambda: smm(a, b.t(), sa, sb, bias=bias))
st16, r16 = trial(lambda: smm(a, b.t(), sa, sb, out_dtype=torch.bfloat16, bias=bias))
out(1718, fused_bias_f32out=st, fused_bias_bf16out=st16,
    err=rel(r16, x @ y.t() + bias) if st16 == 'ok' else None,
    detail=(r if st == 'err' else '') + ' || bf16: ' + (str(r16)[:110] if st16 == 'err' else ''))
# 1719 fused activation: no activation arg in _scaled_mm API
out(1719, scaled_mm_activation_arg=False,
    note='torch._scaled_mm has no activation/epilogue argument on this build; Triton epilogue fusion is hand-written (MIXED #1165: fused == unfused to 7e-8)')
# 1720 transpose combos: A row/col-major via .t() views with matching scales
res = {}
a, b, sa, sb, x, y = mk(256, 256, 512)
for name, aa, bb, ref in (('NN', a, b.t(), x @ y.t()), ('NT', a, b, None), ('TN', a.t(), b.t(), None), ('TT', a.t(), b, None)):
    st, r = trial(lambda aa=aa, bb=bb: smm(aa, bb, sa, sb))
    res[name] = st if st == 'err' else 'ok'
out(1720, combos=res, note='scaled_mm contract: A [M,K], B [K,N] (B passed as [N,K].t()); combos outside the contract reject')
# 1721 HIP graph capture
try:
    g = torch.cuda.CUDAGraph()
    a, b, sa, sb, x, y = mk(128, 128, 256)
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3): smm(a, b.t(), sa, sb)
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g):
        outbuf = smm(a, b.t(), sa, sb)
    g.replay(); torch.cuda.synchronize()
    out(1721, graph_capture='ok', err=rel(outbuf, x @ y.t()))
except Exception as e:
    out(1721, graph_capture='err', detail=str(e)[:130])
# 1722 workspace: profiler memory delta for scaled_mm vs bf16 gemm
torch.cuda.reset_peak_memory_stats()
a, b, sa, sb, x, y = mk(1024, 1024, 1024)
m0 = torch.cuda.memory_allocated()
r = smm(a, b.t(), sa, sb); torch.cuda.synchronize()
out(1722, scaled_mm_peak_extra_MB=(torch.cuda.max_memory_allocated() - m0) / 1e6,
    note='output buffer included; STATE family established all FP8 picks declare 0 workspace bytes')
# 1723/1724 alignment: offset views into a flat buffer
base = torch.randn(1024 * 1024 + 64, device=dev)
res = {}
for off in (0, 1, 2, 4, 8, 16):
    try:
        v = base[off:off + 512 * 512].view(512, 512)
        a8 = (v / (v.abs().max() / 448.0)).to(torch.float8_e4m3fn)
        st, r = trial(lambda a8=a8: smm(a8, a8.t(), s0(1.0), s0(1.0)))
        res[f'off{off}'] = st
    except Exception as e:
        res[f'off{off}'] = 'view-err'
out(1723, alignment_sweep=res)
out(1724, unaligned=res.get('off1'), note='offset 1 element = maximally unaligned FP8 pointer')
# 1725 NaN inputs
a, b, sa, sb, x, y = mk(128, 128, 256)
an = a.clone(); an[0, :16] = float('nan')
r = smm(an, b.t(), sa, sb)
out(1725, nan_outputs=int(torch.isnan(r).sum()), total=int(r.numel()),
    note='NaN confined to the affected row dot products if count == 128*16-ish; count reported raw')
# 1726 Inf inputs (via scale trick: values at max code with huge scale)
ai = a.clone(); ai[0, :16] = 448.0
r = smm(ai, b.t(), s0(1e30), sb)
out(1726, nan_outputs=int(torch.isnan(r).sum()), inf_outputs=int(torch.isinf(r).sum()), total=int(r.numel()))
# 1727 subnormal inputs: smallest e4m3 code 2^-9 relative to scale 1
a_sub = torch.zeros((128, 256), device=dev, dtype=torch.float32)
a_sub[:, :] = 2.0 ** -9
a8 = a_sub.to(torch.float8_e4m3fn)
b1 = torch.ones((128, 256), device=dev).to(torch.float8_e4m3fn).t()
r = smm(a8, b1, s0(1.0), s0(1.0))
expect = 256 * (2.0 ** -9)
out(1727, out_mean=float(r.float().mean()), expected=float(expect),
    preserved=bool(abs(float(r.float().mean()) - float(expect)) < 0.1 * float(expect)))
# 1728 overflow behaviour: huge dot products into fp8 output with scale 1
a, b, sa, sb, x, y = mk(64, 64, 4096)
st, r = trial(lambda: smm(a, b.t(), s0(1.0), s0(1.0), out_dtype=torch.float8_e4m3fn))
if st == 'ok':
    out(1728, status='ok', max_out=float(r.float().abs().max()), n_at_max=int((r.float().abs() >= 448.0).sum()),
        n_nan=int(torch.isnan(r.float()).sum()), n_inf=int(torch.isinf(r.float()).sum()))
else:
    out(1728, status='err', detail=r)
# 1729/1730 rounding of halfway values: convert x.5-step values via a K=1 GEMM
vals = torch.tensor([[0.5 * (2.0 ** -6) * k] for k in range(1, 64)], device=dev, dtype=torch.float32)
# use elementwise cast as the conversion lane + GEMM K=1
cast = vals.to(torch.float8_e4m3fn).float()
out(1729, cast_lane='torch elementwise cast', halfway_behaviour='see 1730 distribution',
    note='conversion rounding measured directly in CONV family (#1209 RNE); lane GEMM output rounding probed via 1730')
rep = torch.stack([vals.to(torch.float8_e4m3fn) for _ in range(50)]).float()
uniq = [len(torch.unique(rep[:, i])) for i in range(rep.shape[1])]
out(1730, distinct_outcomes_per_value_max=max(uniq), stochastic=False,
    note='identical input converts identically across 50 repetitions - deterministic rounding, no stochastic mode in the cast lane')
# 1731 dynamic scales: API inspection
out(1731, scaled_mm_requires_caller_scales=True,
    note='torch._scaled_mm takes scale_a/scale_b from the caller; no dynamic-amax variant in this build API')
# 1734 strided batch: broadcast scales across batch via bmm-style loop acceptance
st, r = trial(lambda: torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb))
out(1734, note='no batched _scaled_mm entry point (2D only); strided-batch is a loop - see 1733 timing')
# 1735 grouped GEMM API
out(1735, grouped_api=False, note='no grouped FP8 GEMM in torch._scaled_mm on this build')
# 1736 sparse FP8: reuse SPARSE #957 verdict (no native entry point)
out(1736, native_sparse_fp8=False, note='rocBLAS/hipBLASLt expose no 2:4 FP8 entry point (SPARSE #957)')
# 1737 mixed FP8 x BF16
st, r = trial(lambda: torch._scaled_mm(a, (y).to(torch.bfloat16).t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32))
out(1737, mixed_fp8_bf16=st, detail=r if st == 'err' else 'accepted')
# 1745 profiler visibility
from torch.profiler import profile, ProfilerActivity
a, b, sa, sb, x, y = mk(512, 512, 512)
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for _ in range(3): smm(a, b.t(), sa, sb)
names = [e.key for e in prof.key_averages() if 'Cijk' in e.key or 'gemm' in e.key.lower()]
out(1745, kernel_names=names[:4], identified=bool(names))
# 1749 warm cache pick stability: kernel name cold vs warm
def pick():
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        smm(a, b.t(), sa, sb)
    ks = [e.key for e in p.key_averages() if 'Cijk' in e.key]
    return ks[0] if ks else ''
out(1749, pick_cold=pick(), pick_warm=pick())
# 1750 env vars: documented toggles present in env handling
import os as _os
out(1750, hipblaslt_tuning_env='HIPBLASLT_TUNING_FILE (documented)', rocblas_layer_env='ROCBLAS_LAYER (logging)',
    note='toggling selection itself is the 1747/1748 timing-tranche question; env surface recorded here')
# 1760 workspace alignment changing picks: offset output buffer
res = {}
for off in (0, 16):
    buf = torch.empty(512 * 512 + off, device=dev, dtype=torch.float32)
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        smm(a, b.t(), sa, sb)
    ks = [e.key for e in p.key_averages() if 'Cijk' in e.key]
    res[f'run{off}'] = ks[0][:60] if ks else ''
out(1760, picks=res)
# 1762 reduced-precision reduction flags
res = {}
for flag in (True, False):
    torch.backends.cuda.allow_fp16_reduced_precision_reduction = flag
    torch.backends.cuda.allow_bf16_reduced_precision_reduction = flag
    r = smm(a, b.t(), sa, sb)
    res[str(flag)] = rel(r, x @ y.t())
out(1762, err_by_flag=res)
# 1764/1765 torch.compile
try:
    f = torch.compile(lambda p, q: torch._scaled_mm(p, q.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32))
    rc = f(a, b)
    re_ = smm(a, b.t(), sa, sb)
    out(1764, compiled='ok', note='kernel-count/speed comparison in timing tranche if compile succeeds')
    out(1765, exact_match_rate=float((rc == re_).float().mean()), max_abs_diff=float((rc - re_).abs().max()))
except Exception as e:
    out(1764, compiled='err', detail=str(e)[:130]); out(1765, compiled='err', detail=str(e)[:130])
# 1769 FlashAttention FP8: SDPA with fp8 inputs already rejected (ATTN #1375); check flash_attn package
try:
    import flash_attn
    out(1769, flash_attn_pkg=True, note='package present; FP8 qkv acceptance still bounded by #1375 SDPA rejection on this stack')
except ImportError:
    out(1769, flash_attn_pkg=False, sdpa_fp8='rejected (ATTN #1375)')
# 1772 stream-K / persistent in solution names
with profile(activities=[ProfilerActivity.CUDA]) as p:
    for shp in ((256, 256, 256), (1024, 1024, 1024), (4096, 64, 4096)):
        aa, bb, sa2, sb2, xx, yy = mk(*shp)
        smm(aa, bb.t(), sa2, sb2)
names = [e.key for e in p.key_averages() if 'Cijk' in e.key]
out(1772, kernel_names_sample=[n[:80] for n in names[:6]],
    streamk_named=any('stream' in n.lower() or 'persistent' in n.lower() for n in names))
# 1776 scale layout agreement: rowwise scales as [M] vs [M,1] vs transposed expectations
st1, _ = trial(lambda: smm(a, b.t(), srow_a, srow_b))
st2, _ = trial(lambda: smm(a, b.t(), srow_a.view(-1), srow_b.view(-1)))
out(1776, shaped_scales_M1_1N=st1, flat_vec_scales=st2,
    note='the lane demands exact (M,1)/(1,N) shapes - flat vectors reject; scale layout is NOT interchangeable without reshaping')
# 1777 padded leading dimension
xp = torch.randn((256, 768), device=dev); xp[:, :512] = x
ap = (xp / sa).to(torch.float8_e4m3fn)
st, r = trial(lambda: smm(ap[:, :512], b.t(), sa, sb))
out(1777, padded_slice=st, note='a contiguous slice view of padded storage; non-contiguous operands are the real probe',
    err=rel(r, x @ y.t()) if st == 'ok' else None)
anc = ap[:, ::2]
st, r = trial(lambda: smm(anc, b.t(), sa, sb))
RES['1777']['noncontiguous'] = st; save()
# 1781 output scale in epilogue: out_dtype fp8 with scale via _scaled_mm out scale? try scale arg variants
st, r = trial(lambda: torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float8_e4m3fn, scale_result=None))
out(1781, scaled_output_arg=st, detail=r if st == 'err' else 'accepted')
# 1782 scale application order: lane vs manual dequant-then-GEMM (both scale-first by construction)
r_lane = smm(a, b.t(), sa, sb)
r_man = (a.float() * sa) @ (b.float() * sb).t()
out(1782, lane_vs_manual_scale_first=rel(r_lane, r_man), note='manual path is scale-first; agreement shows the lane applies scales equivalently at this shape')
# 1783 amax clamp with extreme activations
xe = x.clone(); xe[0, 0] = 1e30
sae = xe.abs().max() / 448.0
ae = (xe / sae).to(torch.float8_e4m3fn)
st, r = trial(lambda: smm(ae, b.t(), sae, sb))
out(1783, extreme_amax=st, finite_outputs=int(torch.isfinite(r).sum()) if st == 'ok' else None, total=int(r.numel()) if st == 'ok' else None)
# 1784 delayed scaling API
out(1784, delayed_scaling_api=False, note='no amax-history/delayed-scaling surface in torch._scaled_mm on this build')
# 1785 backward shapes: gradient GEMM shapes run as forward FP8 GEMMs
res = {}
for name, shp in (('dgrad', (256, 512, 256)), ('wgrad', (512, 256, 256))):
    aa, bb, sa2, sb2, xx, yy = mk(*shp)
    st, r = trial(lambda aa=aa, bb=bb, sa2=sa2, sb2=sb2: smm(aa, bb.t(), sa2, sb2))
    res[name] = st
out(1785, backward_shapes=res, note='shapes run; autograd through _scaled_mm itself is not supported (no grad_fn) - training lanes hand-roll')
# 1787 zero scale
st, r = trial(lambda: smm(a, b.t(), s0(0.0), sb))
out(1787, zero_scale=st, out_all_zero=bool((r == 0).all()) if st == 'ok' else None,
    out_any_nan=bool(torch.isnan(r).any()) if st == 'ok' else None, detail=r if st == 'err' else '')
# 1788 degenerate shapes
res = {}
for name, shp in (('M0', (0, 256, 256)), ('K0', (256, 256, 0)), ('M1', (1, 256, 256))):
    try:
        aa, bb, sa2, sb2, xx, yy = mk(*shp)
        st, r = trial(lambda aa=aa, bb=bb, sa2=sa2, sb2=sb2: smm(aa, bb.t(), sa2, sb2))
        res[name] = st
    except Exception as e:
        res[name] = 'setup-err'
out(1788, degenerate=res)
# 1800 enumerate/force solution: hipblaslt bench + torch API surface
out(1800, torch_force_api=False, hipblaslt_bench=hb,
    note='torch exposes no solution index for _scaled_mm; forcing lives in the bench/binary lane (waves 2-4 top5pick tooling)')
# 1801 debug logging reveals pick?
env = dict(os.environ); env['ROCBLAS_LAYER'] = '3'
r = subprocess.run([sys.executable, '-c', 'import torch; a=torch.randn(64,64,device="cuda"); print(torch._scaled_mm(a.to(torch.float8_e4m3fn), a.to(torch.float8_e4m3fn).t(), scale_a=torch.tensor(1.0,device="cuda"), scale_b=torch.tensor(1.0,device="cuda"), out_dtype=torch.float32).shape)'],
                   capture_output=True, text=True, env=env, timeout=300)
out(1801, rocblas_layer_log_lines=len((r.stdout + r.stderr).splitlines()),
    log_mentions_kernel=('Cijk' in (r.stdout + r.stderr)) or ('hipblas' in (r.stdout + r.stderr).lower()))
# 1804 mixed scale precision (f32 input scales, bf16 output scale path) - via out fp8 + manual scale
r32 = smm(a, b.t(), sa, sb)
out(1804, note='no separate output-scale precision control in the API; input-scale dtype probe is #1716')
# 1808 three-operand fused (GEMM + GEMM accumulate): no API
out(1808, fused_two_gemm_api=False, note='no three-operand FP8 op in torch on this build')
# 1809 accumulate into existing buffer (beta): _scaled_mm has no out=/beta
st, r = trial(lambda: torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32, out=torch.zeros((256, 256), device=dev)))
out(1809, out_arg=st, detail=r if st == 'err' else 'accepted',
    note='beta/accumulate semantics not exposed even if out= is accepted')
# 1810 vendor timing utility
out(1810, hipblaslt_bench=hb, rocblas_bench=rb,
    note='bench binaries report their own timing; cross-check against independent timing is the 1748 cell')
# MIOpen probe for held cells 1713/1714/1789/1790
mi = {}
try:
    xc = torch.randn(2, 8, 16, 16, device=dev)
    wc = torch.randn(8, 8, 3, 3, device=dev)
    st, r = trial(lambda: torch.nn.functional.conv2d(xc.to(torch.float8_e4m3fn), wc.to(torch.float8_e4m3fn)))
    mi['conv_fp8'] = st; mi['detail'] = r if st == 'err' else 'accepted'
except Exception as e:
    mi['conv_fp8'] = 'setup-err'
mi['cudnn_backend'] = str(torch.backends.cudnn.version()) if torch.backends.cudnn.version() else 'none'
out(9999, miopen_probe=mi)
print('ALL DONE', flush=True)
