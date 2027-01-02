import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""LANE final repairs: 1785/1788 with 2D operands, 1777 true non-contiguous view."""
import json, os
import torch
OUT = os.path.expanduser('~/fp8-2000-run-out/lane_gpu1.json')
RES = json.load(open(OUT))
def save(): json.dump(RES, open(OUT, 'w'), default=float)
def out(n, **kw):
    RES[str(n)] = kw; save()
    print(f'RESULT {n} ' + json.dumps(kw, default=float)[:300], flush=True)
dev = 'cuda'
def smm(a, b, sa, sb, out_dtype=torch.float32):
    return torch._scaled_mm(a, b, scale_a=sa, scale_b=sb, out_dtype=out_dtype)
def trial(fn):
    try:
        r = fn(); torch.cuda.synchronize(); return ('ok', r)
    except Exception as e:
        return ('err', str(e))
def s0(v): return torch.tensor(float(v), device=dev)
def mk2(M, N, K, seed):
    gg = torch.Generator(device=dev).manual_seed(seed)
    xx = torch.randn((M, K), device=dev, generator=gg); yy = torch.randn((N, K), device=dev, generator=gg)
    sa2 = (xx.abs().max() / 448.0) if xx.numel() else s0(1.0); sb2 = (yy.abs().max() / 448.0) if yy.numel() else s0(1.0)
    return (xx / sa2).to(torch.float8_e4m3fn), (yy / sb2).to(torch.float8_e4m3fn), sa2, sb2
res = {}
for name, shp in (('dgrad', (256, 512, 256)), ('wgrad', (512, 256, 256))):
    aa, bb, sa2, sb2 = mk2(*shp, seed=5)
    st, r = trial(lambda aa=aa, bb=bb, sa2=sa2, sb2=sb2: smm(aa, bb.t(), sa2, sb2))
    res[name] = st if st == 'ok' else 'err: ' + r[-100:]
out(1785, backward_shapes=res, repaired='first run built 3D tensors by mistake',
    note='backward-pass GEMM shapes run fine as FP8 GEMMs; _scaled_mm itself has no autograd')
res = {}
for name, shp in (('M0', (0, 256, 256)), ('K0', (256, 256, 0)), ('N0', (256, 0, 256)), ('M1', (1, 256, 256))):
    try:
        aa, bb, sa2, sb2 = mk2(*shp, seed=7)
        st, r = trial(lambda aa=aa, bb=bb, sa2=sa2, sb2=sb2: smm(aa, bb.t(), sa2, sb2))
        res[name] = st if st == 'ok' else 'err: ' + r[-100:]
    except Exception as e:
        res[name] = 'setup-err: ' + str(e)[:80]
out(1788, degenerate=res, repaired='first run built 3D tensors by mistake')
# 1777 true non-contiguous: data in the first 512 cols of a 1024-wide buffer, no .contiguous()
gg = torch.Generator(device=dev).manual_seed(3)
x = torch.randn((256, 512), device=dev, generator=gg); y = torch.randn((256, 512), device=dev, generator=gg)
sa = x.abs().max() / 448.0; sb = y.abs().max() / 448.0
b = (y / sb).to(torch.float8_e4m3fn)
buf = torch.zeros((256, 1024), device=dev)
buf[:, :512] = (x / sa)
anc = buf.to(torch.float8_e4m3fn)[:, :512]
print('anc contiguous?', anc.is_contiguous(), flush=True)
st, r = trial(lambda: smm(anc, b.t(), sa, sb))
out(1777, padded_storage_noncontig_view=st, detail=r[-140:] if st == 'err' else '',
    note='padded contiguous slice accepted in the earlier run; a genuinely non-contiguous operand view is this probe')
print('ALL DONE', flush=True)
