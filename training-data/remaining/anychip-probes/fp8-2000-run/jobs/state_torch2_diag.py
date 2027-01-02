#!/usr/bin/env python3
"""Session 7 diag for #630: per-call times by shape, cache kept vs flushed."""
import os, sys
VP = os.path.expanduser('~/torch211-venv')
if os.path.realpath(sys.prefix) != os.path.realpath(VP):
    os.execv(os.path.join(VP, 'bin', 'python'), [os.path.join(VP, 'bin', 'python')] + sys.argv)
import time
import torch
dev = 'cuda'; E4 = torch.float8_e4m3fn
def mk(M, N, K, seed=1):
    g = torch.Generator(device=dev).manual_seed(seed)
    a = (torch.randn(M, K, generator=g, device=dev) * 0.5).to(E4).contiguous()
    b = (torch.randn(N, K, generator=g, device=dev) * 0.5).to(E4).contiguous()
    return a, b, torch.tensor([0.05], device=dev), torch.tensor([0.05], device=dev)
def smm(a, b, sa, sb):
    return torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32)
A = mk(512, 512, 512, seed=8); B = mk(2048, 2048, 1024, seed=9)
def one(t):
    a, b, sa, sb = t
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    s.record(); o = smm(a, b, sa, sb); e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e)
for mode in ('keep', 'flush'):
    tot = 0.0; per = []
    for r in range(3):
        for tag, t in (('A', A), ('B', B), ('A', A)):
            if mode == 'flush': torch.cuda.empty_cache()
            v = one(t); per.append(f'{tag}:{v:.3f}'); tot += v
    print(f'{mode}: total={tot:.3f} ms  ' + ' '.join(per), flush=True)
# and: keep mode but with outputs HELD (not freed) - separates output-reuse effects
held = []
tot = 0.0; per = []
for r in range(3):
    for tag, t in (('A', A), ('B', B), ('A', A)):
        a, b, sa, sb = t
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(); o = smm(a, b, sa, sb); e.record(); torch.cuda.synchronize()
        held.append(o); v = s.elapsed_time(e); per.append(f'{tag}:{v:.3f}'); tot += v
print(f'keep-held-outputs: total={tot:.3f} ms  ' + ' '.join(per), flush=True)
print('diag done', flush=True)
