import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""WHY W35: first-two-position attention error elevation (#810).
Synthetic single-head attention, many queries; leave-one-in FP8
quantisation per position, under two K-norm profiles (flat vs
sink-shaped). Does the elevation follow the K-norm anatomy?"""
import json, time, os
import torch
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
assert '9070' in torch.cuda.get_device_name(0)
torch.manual_seed(3)
S, D, Q = 256, 64, 512
res = {}
for profile in ('flat', 'sink'):
    K = torch.randn(S, D, device='cuda')
    if profile == 'sink':
        K[0] *= 3.0; K[1] *= 2.5
    V = torch.randn(S, D, device='cuda')
    Qm = torch.randn(Q, D, device='cuda')
    scale_k = K.abs().max() / 448.0
    scale_v = V.abs().max() / 448.0
    def attn(Ku, Vu):
        s = (Qm @ Ku.T) / (D ** 0.5)
        w = torch.softmax(s, dim=-1)
        return w @ Vu
    ref = attn(K, V)
    errs = []
    for j in range(S):
        Kq = K.clone()
        Kq[j] = (K[j] / scale_k).to(torch.float8_e4m3fn).float() * scale_k
        Vq = V.clone()
        Vq[j] = (V[j] / scale_v).to(torch.float8_e4m3fn).float() * scale_v
        o = attn(Kq, Vq)
        errs.append(float(((o - ref) ** 2).mean().sqrt() / (ref ** 2).mean().sqrt()))
    kn = K.norm(dim=-1)
    res[profile] = {'err_pos0': errs[0], 'err_pos1': errs[1],
                    'err_median_rest': float(torch.tensor(errs[2:]).median()),
                    'err_mean_rest': float(torch.tensor(errs[2:]).mean()),
                    'knorm0': float(kn[0]), 'knorm1': float(kn[1]), 'knorm_med': float(kn.median())}
    hb(f"{profile}: err0 {errs[0]:.5f} err1 {errs[1]:.5f} med_rest {res[profile]['err_median_rest']:.5f} | knorms {float(kn[0]):.1f}/{float(kn[1]):.1f}/med {float(kn.median()):.1f}")
with open(os.path.expanduser('~/fp8-2000-run-out/why2_w35.json'), 'w') as fh: json.dump(res, fh, indent=1)
hb('WROTE why2_w35.json')
print('DONE')
