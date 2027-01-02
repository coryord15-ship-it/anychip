#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
import re, subprocess
CHILD = r'''
import numpy as np, torch, sys
dev = 'cuda'; E4 = torch.float8_e4m3fn
rng = np.random.default_rng(7)
M, K, N = 1024, 1024, 1024
a = torch.tensor(rng.standard_normal((M, K)) * 0.05, dtype=torch.float64).to(E4).to(dev)
b = torch.tensor(rng.standard_normal((N, K)) * 0.05, dtype=torch.float64).to(E4).to(dev)
mode = sys.argv[1]
s1 = torch.tensor(1.0, device=dev)
if mode == 'tensorwise_bf16':
    o = torch._scaled_mm(a, b.t(), scale_a=s1, scale_b=s1, out_dtype=torch.bfloat16)
elif mode == 'rowwise_bf16':
    sa = torch.tensor(rng.uniform(0.5, 1.5, (M, 1)), dtype=torch.float32, device=dev)
    sb = torch.tensor(rng.uniform(0.5, 1.5, (1, N)), dtype=torch.float32, device=dev)
    o = torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
torch.cuda.synchronize()
print('CHILD_DONE', mode)
'''
def norm(lines):
    out = set()
    for l in lines:
        l = re.sub(r'0x[0-9a-f]+', 'PTR', l)
        l = re.sub(r'\[\d{4}-\d{2}-\d{2} [^\]]*\]', '[TIME]', l)
        l = re.sub(r'\[\d+\]', '[PID]', l)
        out.add(l.strip())
    return out
sets = {}
for mode in ('tensorwise_bf16', 'rowwise_bf16'):
    env = dict(os.environ); env['HIPBLASLT_LOG_MASK'] = '1'; env['HIPBLASLT_LOG_LEVEL'] = '5'
    r = subprocess.run([sys.executable, '-c', CHILD, mode], capture_output=True, text=True, env=env, timeout=600)
    sets[mode] = norm(r.stderr.splitlines())
    print(mode, 'unique normalised lines:', len(sets[mode]), 'ok:', 'CHILD_DONE' in r.stdout)
only_tw = sets['tensorwise_bf16'] - sets['rowwise_bf16']
only_rw = sets['rowwise_bf16'] - sets['tensorwise_bf16']
print('--- only tensorwise_bf16:')
for l in sorted(only_tw): print('  ', l[:350])
print('--- only rowwise_bf16:')
for l in sorted(only_rw): print('  ', l[:350])
