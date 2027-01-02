import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""Conv fix: (1) MIOpen probe redone with the types this build actually
declares (miopenFloat8_fnuz) + solution-count census; (2) per-channel
im2col arm fixed (scale_a was applied twice); (3) a larger conv shape
for the #1790 speed scope. Merges into why2_conv.json."""
import subprocess, time, json
import numpy as np
import torch
import torch.nn.functional as F
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
OUT = os.path.expanduser('~/fp8-2000-run-out')
W = os.path.expanduser('~/why-phase/conv')
assert '9070' in torch.cuda.get_device_name(0)
res = {}

CPP = r'''
#include <miopen/miopen.h>
#include <cstdio>
int main(){
    miopenHandle_t h; miopenStatus_t st = miopenCreate(&h);
    printf("create %d\n", (int)st);
    miopenTensorDescriptor_t xd, wd, yd; miopenCreateTensorDescriptor(&xd); miopenCreateTensorDescriptor(&wd); miopenCreateTensorDescriptor(&yd);
    printf("set x %d\n", (int)miopenSet4dTensorDescriptor(xd, miopenFloat8_fnuz, 2, 32, 28, 28));
    printf("set w %d\n", (int)miopenSet4dTensorDescriptor(wd, miopenFloat8_fnuz, 64, 32, 3, 3));
    printf("set y %d\n", (int)miopenSet4dTensorDescriptor(yd, miopenFloat8_fnuz, 2, 64, 28, 28));
    miopenConvolutionDescriptor_t cd; miopenCreateConvolutionDescriptor(&cd);
    printf("init %d\n", (int)miopenInitConvolutionDescriptor(cd, miopenConvolution, 1, 1, 1, 1, 1, 1));
    size_t cnt = 999;
    st = miopenConvolutionForwardGetSolutionCount(h, wd, xd, cd, yd, &cnt);
    printf("solution-count status %d count %zu\n", (int)st, cnt);
    size_t ws = 0;
    st = miopenConvolutionForwardGetWorkSpaceSize(h, wd, xd, cd, yd, &ws);
    printf("workspace-query status %d ws %zu\n", (int)st, ws);
    return 0;
}
'''
open(f'{W}/mioprobe2.cpp', 'w').write(CPP)
r = subprocess.run(f'cd {W} && /opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 mioprobe2.cpp -o mioprobe2 -lMIOpen > mb2.log 2>&1; echo RC=$?; tail -2 mb2.log',
                   shell=True, capture_output=True, text=True)
hb('build: ' + r.stdout.strip().replace('\n', ' | ')[:200])
if os.path.exists(f'{W}/mioprobe2'):
    r = subprocess.run(f'{W}/mioprobe2', shell=True, capture_output=True, text=True)
    res['miopen_fnuz_probe'] = (r.stdout + r.stderr).strip()[:500]
    hb(f'fnuz probe: {res["miopen_fnuz_probe"]}')

def conv_arms(x, w, tag):
    ref = F.conv2d(x.double(), w.double(), padding=1)
    ref_n = float(torch.linalg.norm(ref.float()).item())
    N_, Cin, H, Wd = x.shape; Cout = w.shape[0]
    cols = F.unfold(x, 3, padding=1)
    _, KL, L = cols.shape
    A2 = cols.permute(0, 2, 1).reshape(N_ * L, KL)
    W2 = w.reshape(Cout, KL)
    sa = float(A2.abs().max().item()) / 448.0
    Aq = (A2 / sa).to(torch.float8_e4m3fn)
    sa_t = torch.tensor([sa], device='cuda')
    # per-tensor
    sb = float(W2.abs().max().item()) / 448.0
    Wq = (W2 / sb).to(torch.float8_e4m3fn)
    out = torch._scaled_mm(Aq, Wq.t(), scale_a=sa_t, scale_b=torch.tensor([sb], device='cuda'), out_dtype=torch.float32)
    y_pt = out.reshape(N_, L, Cout).permute(0, 2, 1).reshape(N_, Cout, H, Wd)
    # per-channel: codes per Cout row, sb folded AFTER the GEMM (sa inside only)
    sbc = W2.abs().amax(dim=1) / 448.0
    Wqc = (W2 / sbc.unsqueeze(1)).to(torch.float8_e4m3fn)
    outc = torch._scaled_mm(Aq, Wqc.t(), scale_a=sa_t, scale_b=torch.tensor([1.0], device='cuda'), out_dtype=torch.float32)
    outc = outc * sbc.unsqueeze(0)
    y_pc = outc.reshape(N_, L, Cout).permute(0, 2, 1).reshape(N_, Cout, H, Wd)
    xb, wb = x.to(torch.bfloat16), w.to(torch.bfloat16)
    y_b = F.conv2d(xb, wb, padding=1)
    flops = 2 * N_ * Cout * H * Wd * Cin * 9
    def timeit(fn, n=15):
        fn(); torch.cuda.synchronize(); ts = []
        for _ in range(n):
            torch.cuda.synchronize(); s = time.perf_counter(); fn(); torch.cuda.synchronize()
            ts.append(time.perf_counter() - s)
        return float(np.median(ts))
    t_bf = timeit(lambda: F.conv2d(xb, wb, padding=1))
    def full_pt():
        c = F.unfold(x, 3, padding=1); a = c.permute(0, 2, 1).reshape(N_ * L, KL)
        aq = (a / sa).to(torch.float8_e4m3fn)
        o = torch._scaled_mm(aq, Wq.t(), scale_a=sa_t, scale_b=torch.tensor([sb], device='cuda'), out_dtype=torch.float32)
        return o
    t_fp = timeit(full_pt)
    r_ = {'sa': sa, 'sb': sb,
          'err_pt': float(torch.linalg.norm((y_pt - ref.float()).float()).item() / ref_n),
          'err_pc': float(torch.linalg.norm((y_pc - ref.float()).float()).item() / ref_n),
          'err_bf16': float(torch.linalg.norm((y_b.float() - ref.float()).float()).item() / ref_n),
          'bf16_ms': t_bf * 1000, 'bf16_tf': flops / t_bf / 1e12,
          'im2col_ms': t_fp * 1000, 'im2col_tf': flops / t_fp / 1e12}
    hb(f'{tag}: {r_}')
    return r_

res['small_fixed'] = conv_arms(torch.randn(2, 32, 28, 28, device='cuda') * 0.8,
                               torch.randn(64, 32, 3, 3, device='cuda') * 0.3, 'small')
torch.manual_seed(3)
res['large'] = conv_arms(torch.randn(8, 128, 56, 56, device='cuda') * 0.6,
                         torch.randn(128, 128, 3, 3, device='cuda') * 0.2, 'large')

d = json.load(open(f'{OUT}/why2_conv.json'))
d.update(res)
json.dump(d, open(f'{OUT}/why2_conv.json', 'w'), indent=1)
hb('merged')
print('DONE')
