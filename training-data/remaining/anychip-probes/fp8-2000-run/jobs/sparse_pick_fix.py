import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
import json
import numpy as np
import torch
from torch.profiler import profile, ProfilerActivity
dev = 'cuda'
OUT = os.path.expanduser('~/fp8-2000-run-out')
R = json.load(open(f'{OUT}/sparse_pc1.json'))
for k in ('980', '989', '990'):
    print(k, json.dumps(R.get(k), default=float)[:600], flush=True)
rng = np.random.default_rng(555)
M, K, N = 256, 512, 256
A = rng.standard_normal((M, K)) * 0.7
B = rng.standard_normal((K, N)) * 0.5
def scaled_mm(Ax, Bx):
    At = torch.tensor(Ax, dtype=torch.float64, device=dev)
    sa = At.abs().max() / 448.0
    Aq = (At / sa).to(torch.float8_e4m3fn)
    Bm = torch.tensor(Bx.T.copy(), dtype=torch.float64, device=dev)
    sb = Bm.abs().max() / 448.0
    Bq = (Bm / sb).to(torch.float8_e4m3fn)
    return torch._scaled_mm(Aq, Bq.t(), scale_a=sa.to(torch.float32).reshape(()), scale_b=sb.to(torch.float32).reshape(()), out_dtype=torch.float32)
def pick_of(Ax, Bx):
    for _ in range(3): scaled_mm(Ax, Bx)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(5): scaled_mm(Ax, Bx)
        torch.cuda.synchronize()
    names = [e.key for e in prof.key_averages() if e.device_type == torch.autograd.DeviceType.CUDA]
    gemm = [n for n in names if 'Cijk' in n or 'gemm' in n.lower()]
    return (gemm[0][:80] if gemm else names)
mA = rng.random(A.shape) >= 0.5; mB = rng.random(B.shape) >= 0.5
print('RESULT 955', json.dumps({'dense': pick_of(A, B), 'sparse_act': pick_of(A * mA, B), 'sparse_weight': pick_of(A, B * mB)}), flush=True)
picks = {}
for rate in (0.0, 0.5, 0.9, 0.99):
    picks[str(rate)] = pick_of(A, B * (rng.random(B.shape) >= rate))
print('RESULT 975', json.dumps({'picks': picks, 'any_change': len({str(v) for v in picks.values()}) > 1}), flush=True)
