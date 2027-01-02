#!/usr/bin/env python3
"""Session 7 addendum: #563 wsalloc (raw) + #591 B-operand cache residency (torch)."""
import os, sys
VP = os.path.expanduser('~/torch211-venv')
if os.path.realpath(sys.prefix) != os.path.realpath(VP):
    os.execv(os.path.join(VP, 'bin', 'python'), [os.path.join(VP, 'bin', 'python')] + sys.argv)
import subprocess
import torch
SB = '~/fp8-state/statebench'
for shape in ((512, 512, 512), (2048, 2048, 4096)):
    r = subprocess.run([SB, 'wsalloc', 'e4m3', 'TN'] + [str(x) for x in shape], capture_output=True, text=True, timeout=600)
    for line in r.stdout.splitlines():
        if line.strip().startswith('{') and 'wsalloc' in line: print(line.strip(), flush=True)
    print('rc=', r.returncode, 'err=', r.stderr[-150:], flush=True)

dev = 'cuda'; E4 = torch.float8_e4m3fn
def mk(M, N, K, seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    a = (torch.randn(M, K, generator=g, device=dev) * 0.5).to(E4).contiguous()
    b = (torch.randn(N, K, generator=g, device=dev) * 0.5).to(E4).contiguous()
    return a, b, torch.tensor([0.05], device=dev), torch.tensor([0.05], device=dev)
def smm(a, b, sa, sb):
    return torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32)
def single(fn):
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    s.record(); r = fn(); e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e)
M, N, K = 1024, 2048, 4096   # B operand = 8 MiB
a, b0, sa, sb = mk(M, N, K, seed=1)
bs = [mk(M, N, K, seed=100 + i)[1] for i in range(16)]  # 16 x 8 MiB = 128 MiB rotation
evict = torch.empty(160 * 1024 * 1024, dtype=torch.uint8, device=dev)
for _ in range(5): smm(a, b0, sa, sb)
torch.cuda.synchronize()
same, rot, ev = [], [], []
for r in range(9):
    same.append(round(single(lambda: smm(a, b0, sa, sb)), 4))
    rot.append(round(single(lambda: smm(a, bs[r % 16], sa, sb)), 4))
    evict.fill_(1)
    ev.append(round(single(lambda: smm(a, b0, sa, sb)), 4))
print(f'591 same_B_ms={same}', flush=True)
print(f'591 rotating_B_ms={rot}', flush=True)
print(f'591 after_evict_write_ms={ev}', flush=True)
print('state_addendum COMPLETE', flush=True)
