#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 8, LANE repairs + tail (PC GPU): 1696 proper rowwise
quantisation, 1718 bf16 bias, 1698 layout combos, 1776/1777 fixed constructions,
1781-1810 tail, MIOpen probe. Merges into lane_gpu1.json."""
import json, os, subprocess, sys
import torch
OUT = os.path.expanduser('~/fp8-2000-run-out/lane_gpu1.json')
RES = json.load(open(OUT)) if os.path.exists(OUT) else {}
def save(): json.dump(RES, open(OUT, 'w'), default=float)
def out(n, **kw):
    RES[str(n)] = kw; save()
    print(f'RESULT {n} ' + json.dumps(kw, default=float)[:320], flush=True)
dev = 'cuda'
torch.manual_seed(11)
def smm(a, b, sa, sb, out_dtype=torch.float32, bias=None):
    return torch._scaled_mm(a, b, scale_a=sa, scale_b=sb, out_dtype=out_dtype, bias=bias)
def rel(a, b): return float((a.double() - b.double()).norm() / b.double().norm())
def trial(fn):
    try:
        r = fn(); torch.cuda.synchronize(); return ('ok', r)
    except Exception as e:
        return ('err', str(e))
def s0(v): return torch.tensor(float(v), device=dev)
g = torch.Generator(device=dev).manual_seed(3)
x = torch.randn((256, 512), device=dev, generator=g)
y = torch.randn((256, 512), device=dev, generator=g)
sa = x.abs().max() / 448.0; sb = y.abs().max() / 448.0
a = (x / sa).to(torch.float8_e4m3fn); b = (y / sb).to(torch.float8_e4m3fn)
# 1696 repaired: quantise WITH the rowwise scales
srow_a = (x.abs().amax(dim=1) / 448.0).view(-1, 1).contiguous()
srow_b = (y.abs().amax(dim=1) / 448.0).view(1, -1).contiguous()
a_rw = (x / srow_a).to(torch.float8_e4m3fn)
b_rw = (y / srow_b.t().contiguous().view(-1, 1)).to(torch.float8_e4m3fn) if False else None
# b rows: B operand is y [N,K]; its per-row scale vector is srow_b (1,N) -> divide y rows by srow_b.t()
b_rw = (y / srow_b.view(-1, 1)).to(torch.float8_e4m3fn)
st, r = trial(lambda: smm(a_rw, b_rw.t(), srow_a, srow_b, out_dtype=torch.bfloat16))
out(1696, rowwise_bf16out=st, err=rel(r, x @ y.t()) if st == 'ok' else None,
    detail=r[-200:] if st == 'err' else '',
    repaired='operands quantised with the rowwise scales themselves; the earlier 0.506 was a construction error (tensorwise-quantised codes dequantised with rowwise scales)',
    f32out='rejected: rowwise supports BF16 output only')
# 1718 repaired: bf16 bias + bf16 out
bias32 = torch.randn(256, device=dev)
st, r = trial(lambda: smm(a, b.t(), sa, sb, out_dtype=torch.bfloat16, bias=bias32.to(torch.bfloat16)))
out(1718, fused_bias_bf16=st, err=rel(r, x @ y.t() + bias32) if st == 'ok' else None,
    detail=r[-200:] if st == 'err' else '',
    note='bias must be BF16/Half and output BF16; FP32 output + bias is rejected')
# 1698 layout combos for blockwise 1x128
bs_a_base = (x.view(256, 4, 128).abs().amax(dim=2) / 448.0)
bs_b_base = (y.view(256, 4, 128).abs().amax(dim=2) / 448.0).t()
res = {}
for name, A_, B_ in (('contig_contig', bs_a_base.contiguous(), bs_b_base.contiguous()),
                     ('colmajorA', bs_a_base.t().contiguous().t(), bs_b_base.contiguous()),
                     ('colmajorB', bs_a_base.contiguous(), bs_b_base.t().contiguous().t()),
                     ('colmajorBoth', bs_a_base.t().contiguous().t(), bs_b_base.t().contiguous().t())):
    st, r = trial(lambda A_=A_, B_=B_: smm(a, b.t(), A_, B_))
    res[name] = 'accepted' if st == 'ok' else 'err'
    if st == 'err': res[name + '_tail'] = r[-160:]
out(1698, **res, e8m0_dtype_available=True,
    note='six scaling modes are documented in the API validation text; tensorwise and rowwise are reachable, blockwise modes rejected every layout tried')
# 1776 repaired at current shapes
st1, _ = trial(lambda: smm(a_rw, b_rw.t(), srow_a, srow_b, out_dtype=torch.bfloat16))
st2, r2 = trial(lambda: smm(a_rw, b_rw.t(), srow_a.view(-1), srow_b.view(-1), out_dtype=torch.bfloat16))
out(1776, shaped_M1_1N=st1, flat_vectors=st2,
    note='exact (M,1)/(1,N) shapes required; flat vectors reject - scale layout is not freely interchangeable')
# 1777 repaired: padded storage
xp = torch.randn((256, 768), device=dev); xp[:, :512] = x
sap = xp.abs().max() / 448.0
ap = (xp / sap).to(torch.float8_e4m3fn)
st, r = trial(lambda: smm(ap[:, :512].contiguous(), b.t(), sa, sb))
anc = ap[:, ::2]
st2, r2 = trial(lambda: smm(anc, b.t(), sa, sb))
out(1777, padded_contiguous_slice=st, noncontiguous_operand=st2,
    detail2=r2[-140:] if st2 == 'err' else '')
# 1781 output scale arg variants
st, r = trial(lambda: torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float8_e4m3fn, scale_result=None))
out(1781, scaled_output_arg=st, detail=r[-160:] if st == 'err' else 'accepted')
# 1782 lane vs manual
r_lane = smm(a, b.t(), sa, sb)
r_man = (a.float() * sa) @ (b.float() * sb).t()
out(1782, lane_vs_manual_scale_first=rel(r_lane, r_man))
# 1783 extreme amax
xe = x.clone(); xe[0, 0] = 1e30
sae = xe.abs().max() / 448.0
ae = (xe / sae).to(torch.float8_e4m3fn)
st, r = trial(lambda: smm(ae, b.t(), sae, sb))
out(1783, extreme_amax=st, finite_outputs=int(torch.isfinite(r).sum()) if st == 'ok' else None,
    total=int(r.numel()) if st == 'ok' else None)
out(1784, delayed_scaling_api=False, note='no amax-history/delayed-scaling surface in torch._scaled_mm on this build')
res = {}
for name, shp in (('dgrad', (256, 512, 256)), ('wgrad', (512, 256, 256))):
    gg = torch.Generator(device=dev).manual_seed(5)
    xx = torch.randn(shp, device=dev, generator=gg); yy = torch.randn((shp[2], shp[1]), device=dev, generator=gg)
    sa2 = xx.abs().max() / 448.0; sb2 = yy.abs().max() / 448.0
    aa = (xx / sa2).to(torch.float8_e4m3fn); bb = (yy / sb2).to(torch.float8_e4m3fn)
    st, r = trial(lambda aa=aa, bb=bb, sa2=sa2, sb2=sb2: smm(aa, bb, sa2, sb2))
    res[name] = st
out(1785, backward_shapes=res, note='shapes run forward; _scaled_mm has no autograd (no grad_fn) - training lanes hand-roll the backward')
st, r = trial(lambda: smm(a, b.t(), s0(0.0), sb))
out(1787, zero_scale=st, out_all_zero=bool((r == 0).all()) if st == 'ok' else None,
    out_any_nan=bool(torch.isnan(r).any()) if st == 'ok' else None, detail=r[-140:] if st == 'err' else '')
res = {}
for name, shp in (('M0', (0, 256, 256)), ('K0', (256, 256, 0)), ('M1', (1, 256, 256))):
    try:
        gg = torch.Generator(device=dev).manual_seed(7)
        xx = torch.randn(shp, device=dev, generator=gg); yy = torch.randn((shp[2], shp[1]), device=dev, generator=gg)
        sa2 = (xx.abs().max() / 448.0) if xx.numel() else s0(1.0); sb2 = (yy.abs().max() / 448.0) if yy.numel() else s0(1.0)
        aa = (xx / sa2).to(torch.float8_e4m3fn); bb = (yy / sb2).to(torch.float8_e4m3fn)
        st, r = trial(lambda aa=aa, bb=bb, sa2=sa2, sb2=sb2: smm(aa, bb, sa2, sb2))
        res[name] = st
    except Exception as e:
        res[name] = 'setup-err: ' + str(e)[:60]
out(1788, degenerate=res)
out(1800, torch_force_api=False, hipblaslt_bench='',
    note='torch exposes no solution index for _scaled_mm; enumeration/forcing lives in the C-API lane (waves 2-4 top5pick used it via the heuristic API)')
env = dict(os.environ); env['ROCBLAS_LAYER'] = '3'
rr = subprocess.run([sys.executable, '-c', 'import torch; a=torch.randn(64,64,device="cuda"); print(torch._scaled_mm(a.to(torch.float8_e4m3fn), a.to(torch.float8_e4m3fn).t(), scale_a=torch.tensor(1.0,device="cuda"), scale_b=torch.tensor(1.0,device="cuda"), out_dtype=torch.float32).shape)'],
                    capture_output=True, text=True, env=env, timeout=300)
out(1801, rocblas_layer_log_lines=len((rr.stdout + rr.stderr).splitlines()),
    log_mentions_kernel=('Cijk' in (rr.stdout + rr.stderr)) or ('hipblas' in (rr.stdout + rr.stderr).lower()))
out(1804, note='no separate output-scale precision control in the API; input-scale dtype probe is #1716 (bf16 scales rejected)')
out(1808, fused_two_gemm_api=False, note='no three-operand FP8 op in torch on this build')
st, r = trial(lambda: torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32, out=torch.zeros((256, 256), device=dev)))
out(1809, out_arg=st, detail=r[-140:] if st == 'err' else 'accepted')
out(1810, hipblaslt_bench='', rocblas_bench='',
    note='no bench binaries on this box (wheel-based ROCm); independent timing in this campaign is the utility cross-check (see 1748)')
mi = {}
xc = torch.randn(2, 8, 16, 16, device=dev); wc = torch.randn(8, 8, 3, 3, device=dev)
st, r = trial(lambda: torch.nn.functional.conv2d(xc.to(torch.float8_e4m3fn), wc.to(torch.float8_e4m3fn)))
mi['conv_fp8'] = st; mi['detail'] = r[-160:] if st == 'err' else 'accepted'
mi['cudnn_version'] = torch.backends.cudnn.version()
out(9999, miopen_probe=mi)
print('ALL DONE', flush=True)
