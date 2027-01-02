#!/usr/bin/env python3
"""Session 7 addendum: #586 batched GEMM in a graph - raw capturebatch mode
+ torch arm (loop of GEMMs in one graph)."""
import os, sys
VP = os.path.expanduser('~/torch211-venv')
if os.path.realpath(sys.prefix) != os.path.realpath(VP):
    os.execv(os.path.join(VP, 'bin', 'python'), [os.path.join(VP, 'bin', 'python')] + sys.argv)
import json, subprocess
import torch
SB = '~/fp8-state/statebench'
for args in (['capturebatch', 'e4m3', 'TN', '512', '512', '512', '8'],
             ['capturebatch', 'e4m3', 'TN', '128', '128', '4096', '16']):
    r = subprocess.run([SB] + args, capture_output=True, text=True, timeout=600)
    for line in r.stdout.splitlines():
        if line.strip().startswith('{') and 'capturebatch' in line: print(line.strip(), flush=True)
    print('rc=', r.returncode, 'err=', r.stderr[-150:], flush=True)
# torch arm: 8 GEMMs in one graph
E4 = torch.float8_e4m3fn
def mk(M, N, K, seed):
    g = torch.Generator(device='cuda').manual_seed(seed)
    a = (torch.randn(M, K, generator=g, device='cuda') * 0.5).to(E4).contiguous()
    b = (torch.randn(N, K, generator=g, device='cuda') * 0.5).to(E4).contiguous()
    return a, b, torch.tensor([0.05], device='cuda'), torch.tensor([0.05], device='cuda')
parts = [mk(512, 512, 512, 100 + i) for i in range(8)]
refs = [torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32) for a, b, sa, sb in parts]
torch.cuda.synchronize()
statics = [(a.clone(), b.clone(), sa, sb) for a, b, sa, sb in parts]
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    outs = [torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32) for a, b, sa, sb in statics]
g.replay(); torch.cuda.synchronize()
ok = all(torch.equal(o, r) for o, r in zip(outs, refs))
print(f'TORCH_LOOP_GRAPH ok={ok} n_outs={len(outs)}', flush=True)
print('state_586 COMPLETE', flush=True)
