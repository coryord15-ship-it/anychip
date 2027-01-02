#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 6, layout_log: HIPBLASLT_LOG evidence for kernel/pick
identity under scale-layout and output-dtype changes (#450, #477, #478, #499).
Each variant runs in a subprocess with the log env set; stderr is parsed for
rocblaslt_matmul descriptor lines."""
import json, re, subprocess, time
t0 = time.time()
OUTD = os.path.expanduser('~/fp8-2000-run-out'); os.makedirs(OUTD, exist_ok=True)
OUT = f'{OUTD}/layout_log.json'

CHILD = r'''
import numpy as np, torch, sys
dev = 'cuda'; E4 = torch.float8_e4m3fn
rng = np.random.default_rng(7)
M, K, N = 1024, 1024, 1024
a = torch.tensor(rng.standard_normal((M, K)) * 0.05, dtype=torch.float64).to(E4).to(dev)
b = torch.tensor(rng.standard_normal((N, K)) * 0.05, dtype=torch.float64).to(E4).to(dev)
mode = sys.argv[1]
s1 = torch.tensor(1.0, device=dev)
if mode == 'tensorwise_fp32':
    o = torch._scaled_mm(a, b.t(), scale_a=s1, scale_b=s1, out_dtype=torch.float32)
elif mode == 'tensorwise_fp8':
    o = torch._scaled_mm(a, b.t(), scale_a=s1, scale_b=s1, out_dtype=E4)
elif mode == 'tensorwise_bf16':
    o = torch._scaled_mm(a, b.t(), scale_a=s1, scale_b=s1, out_dtype=torch.bfloat16)
elif mode == 'rowwise_bf16':
    sa = torch.tensor(rng.uniform(0.5, 1.5, (M, 1)), dtype=torch.float32, device=dev)
    sb = torch.tensor(rng.uniform(0.5, 1.5, (1, N)), dtype=torch.float32, device=dev)
    o = torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
torch.cuda.synchronize()
print('CHILD_DONE', mode)
'''

def run_mode(mode):
    env = dict(os.environ)
    env['HIPBLASLT_LOG_MASK'] = '1'; env['HIPBLASLT_LOG_LEVEL'] = '5'
    r = subprocess.run([sys.executable, '-c', CHILD, mode], capture_output=True, text=True, env=env, timeout=600)
    lines = [l for l in r.stderr.splitlines() if 'rocblaslt' in l.lower() or 'solution' in l.lower() or 'matmul' in l.lower()]
    return {'child_ok': 'CHILD_DONE' in r.stdout, 'n_log_lines': len(lines), 'sample': lines[:3]}

R = {}
for mode in ('tensorwise_fp32', 'tensorwise_bf16', 'tensorwise_fp8', 'rowwise_bf16'):
    R[mode] = run_mode(mode)
    print(f'[{time.time()-t0:6.1f}s] {mode}: ok={R[mode]["child_ok"]} loglines={R[mode]["n_log_lines"]}', flush=True)
json.dump(R, open(OUT, 'w'), indent=1)
for mode, v in R.items():
    for s in v['sample']:
        print(mode, '::', s[:400])
print('LAYOUT LOG DONE')
