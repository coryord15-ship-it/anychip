import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""Zero-blocked conv legs #1713/#1714/#1789/#1790 (LANE): MIOpen FP8 conv
census (header + descriptor probe + torch error), then the emulation
route: im2col over native FP8 GEMM (_scaled_mm), error + speed +
scale modes, against FP64 reference and the BF16 MIOpen yardstick."""
import subprocess, time, json
import numpy as np
import torch
import torch.nn.functional as F
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
OUT = os.path.expanduser('~/fp8-2000-run-out')
W = os.path.expanduser('~/why-phase/conv')
os.makedirs(W, exist_ok=True)
assert '9070' in torch.cuda.get_device_name(0)
res = {}

# ---- census: header + descriptor probe ----
hdr = open('/opt/rocm/include/miopen/miopen.h').read()
res['header_fp8_tokens'] = sorted(set(w for w in ('miopenFloat8', 'miopenBFloat8', 'MIOPEN_DATA_FLOAT8', 'miopenFloat8_fnuz') if w in hdr))
hb(f'header fp8 tokens: {res["header_fp8_tokens"]}')
if 'miopenFloat8' in hdr:
    CPP = r'''
#include <miopen/miopen.h>
#include <cstdio>
int main(){
    miopenHandle_t h; miopenStatus_t st = miopenCreate(&h);
    printf("create %d\n", (int)st);
    miopenTensorDescriptor_t xd, wd, yd; miopenCreateTensorDescriptor(&xd); miopenCreateTensorDescriptor(&wd); miopenCreateTensorDescriptor(&yd);
    miopenSet4dTensorDescriptor(xd, miopenFloat8, 2, 32, 28, 28);
    miopenSet4dTensorDescriptor(wd, miopenFloat8, 64, 32, 3, 3);
    miopenSet4dTensorDescriptor(yd, miopenFloat8, 2, 64, 28, 28);
    miopenConvolutionDescriptor_t cd; miopenCreateConvolutionDescriptor(&cd);
    miopenInitConvolutionDescriptor(cd, miopenConvolution, 1, 1, 1, 1, 1, 1, miopenCrossCorrelation);
    size_t ws = 0;
    st = miopenConvolutionForwardGetWorkSpaceSize(h, wd, xd, cd, yd, &ws);
    printf("workspace-query status %d ws %zu\n", (int)st, ws);
    int nreq = 4, nret = 0;
    miopenConvAlgoPerf_t perf[4];
    st = miopenFindConvolutionForwardAlgorithm(h, xd, nullptr, wd, nullptr, cd, yd, nullptr, nreq, &nret, perf, nullptr, 0, 0);
    printf("find status %d returned %d\n", (int)st, nret);
    for (int i = 0; i < nret && i < 4; i++) printf("algo %d\n", (int)perf[i].algo);
    return 0;
}
'''
    open(f'{W}/mioprobe.cpp', 'w').write(CPP)
    r = subprocess.run(f'cd {W} && /opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 mioprobe.cpp -o mioprobe -lMIOpen > mb.log 2>&1; echo RC=$?; tail -2 mb.log',
                       shell=True, capture_output=True, text=True)
    hb('mioprobe build: ' + r.stdout.strip().replace('\n', ' | ')[:200])
    if os.path.exists(f'{W}/mioprobe'):
        dummy = torch.zeros(1, device='cuda')  # ensure a HIP context exists in this proc (probe is separate proc; fine)
        r = subprocess.run(f'{W}/mioprobe', shell=True, capture_output=True, text=True)
        res['miopen_probe'] = (r.stdout + r.stderr).strip()[:600]
        hb(f'miopen probe: {res["miopen_probe"]}')

# ---- torch conv attempts ----
x = torch.randn(2, 32, 28, 28, device='cuda') * 0.8
w = torch.randn(64, 32, 3, 3, device='cuda') * 0.3
try:
    y8 = F.conv2d(x.to(torch.float8_e4m3fn), w.to(torch.float8_e4m3fn), padding=1)
    res['torch_fp8_conv'] = f'RAN (unexpected): out {tuple(y8.shape)}'
except Exception as e:
    res['torch_fp8_conv'] = f'ERROR: {type(e).__name__}: {str(e)[:220]}'
hb(f'torch fp8 conv: {res["torch_fp8_conv"]}')

# bf16 MIOpen yardstick: time + kernel names
xb, wb = x.to(torch.bfloat16), w.to(torch.bfloat16)
for _ in range(3): F.conv2d(xb, wb, padding=1)
torch.cuda.synchronize()
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for _ in range(10): F.conv2d(xb, wb, padding=1)
    torch.cuda.synchronize()
names = {}
for e in prof.key_averages():
    if e.self_device_time_total > 0:
        names[e.key] = round(e.self_device_time_total / 1000.0, 3)
res['bf16_conv_kernels'] = dict(sorted(names.items(), key=lambda kv: -kv[1])[:6])
t_b = []
for _ in range(20):
    torch.cuda.synchronize(); s = time.perf_counter()
    F.conv2d(xb, wb, padding=1); torch.cuda.synchronize()
    t_b.append(time.perf_counter() - s)
t_bf16 = float(np.median(t_b))
flops = 2 * 2 * 64 * 28 * 28 * 32 * 9
res['bf16_conv_ms'] = t_bf16 * 1000
res['bf16_conv_tflops'] = flops / t_b / 1e12 if (t_b := t_bf16) else None
hb(f'bf16 conv {t_bf16*1000:.3f} ms, kernels: {list(res["bf16_conv_kernels"])[:3]}')

# ---- im2col FP8 conv (emulation route) ----
ref = F.conv2d(x.double(), w.double(), padding=1)
ref_n = float(torch.linalg.norm(ref.float()).item())
cols = F.unfold(x, 3, padding=1)                      # (N, Cin*9, L) fp32
N_, KL, L = cols.shape
A2 = cols.permute(0, 2, 1).reshape(N_ * L, KL)        # (1568, 288)
W2 = w.reshape(64, KL)                                # (Cout, 288)

def fp8_conv(sa, sb_vec):
    Aq = (A2 / sa).to(torch.float8_e4m3fn)
    if sb_vec is None:
        sb = float(W2.abs().max().item()) / 448.0
        Wq = (W2 / sb).to(torch.float8_e4m3fn)
        out = torch._scaled_mm(Aq, Wq.t(), scale_a=torch.tensor([sa], device='cuda'),
                               scale_b=torch.tensor([sb], device='cuda'), out_dtype=torch.float32)
        return out.reshape(N_, L, 64).permute(0, 2, 1).reshape(N_, 64, 28, 28), sb
    else:
        Wq = (W2 / sb_vec.unsqueeze(1)).to(torch.float8_e4m3fn)
        out = torch._scaled_mm(Aq, Wq.t(), scale_a=torch.tensor([sa], device='cuda'),
                               scale_b=torch.tensor([1.0], device='cuda'), out_dtype=torch.float32)
        out = out * (sa * sb_vec).unsqueeze(0)
        return out.reshape(N_, L, 64).permute(0, 2, 1).reshape(N_, 64, 28, 28), None

sa_t = float(A2.abs().max().item()) / 448.0
y_pt, sb_used = fp8_conv(sa_t, None)
sb_chan = W2.abs().amax(dim=1) / 448.0
y_pc, _ = fp8_conv(sa_t, sb_chan)
res['im2col'] = {
    'sa': sa_t, 'sb_pertensor': sb_used,
    'err_pertensor_rel_l2': float(torch.linalg.norm((y_pt - ref.float()).float()).item() / ref_n),
    'err_perchannel_rel_l2': float(torch.linalg.norm((y_pc - ref.float()).float()).item() / ref_n),
    'err_bf16_rel_l2': float(torch.linalg.norm((F.conv2d(xb, wb, padding=1).float() - ref.float()).float()).item() / ref_n),
}
hb(f'im2col errors: {res["im2col"]}')

def timeit(fn, n=20):
    fn(); torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); s = time.perf_counter(); fn(); torch.cuda.synchronize()
        ts.append(time.perf_counter() - s)
    return float(np.median(ts))
t_fp8_full = timeit(lambda: fp8_conv(sa_t, None))
res['im2col_ms_full'] = t_fp8_full * 1000
res['im2col_tflops_full'] = flops / t_fp8_full / 1e12
hb(f'im2col fp8 full path {t_fp8_full*1000:.3f} ms = {res["im2col_tflops_full"]:.2f} TFLOPS vs bf16 {res["bf16_conv_tflops"]:.2f}')

with open(f'{OUT}/why2_conv.json', 'w') as fh: json.dump(res, fh, indent=1)
hb('WROTE why2_conv.json')
print('DONE')
