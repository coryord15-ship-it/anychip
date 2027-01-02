#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 9: LANE #1741 - per-lane sustained-throughput drift over
10 minutes (thermal/power throttle check per conversion/compute lane).
Lanes: torch FP8 _scaled_mm, Triton FP8 GEMM, torch BF16 GEMM.
TFLOPS sampled at minutes 0,2,4,6,8,10 of a continuous load per lane."""
import subprocess, time, json
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
CHILD = r'''
import torch, time, sys, json
torch.cuda.init()
lane = sys.argv[1]
M = N = 4096; K = 4096
dev = 'cuda'
def bench_fp8():
    a = (torch.randn(M, K, device=dev)*0.05).to(torch.float8_e4m3fn)
    b = (torch.randn(K, N, device=dev)*0.05).to(torch.float8_e4m3fn).t().contiguous().t()
    sa = torch.tensor(1.0, device=dev); sb = torch.tensor(1.0, device=dev)
    f = lambda: torch._scaled_mm(a, b, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
    return f
def bench_bf16():
    a = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    b = torch.randn(K, N, device=dev, dtype=torch.bfloat16)
    return lambda: a @ b
def bench_triton():
    import triton, triton.language as tl
    @triton.jit
    def k(A, B, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        pm = tl.program_id(0); pn = tl.program_id(1)
        rm = pm*BM + tl.arange(0, BM); rn = pn*BN + tl.arange(0, BN); rk = tl.arange(0, BK)
        a = A + rm[:, None]*K + rk[None, :]; b = B + rk[:, None]*N + rn[None, :]
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for kk in range(0, K, BK):
            av = tl.load(a); bv = tl.load(b)
            acc = tl.dot(av, bv, acc)
            a += BK; b += BK*N
        tl.store(C + rm[:, None]*N + rn[None, :], acc.to(tl.float8e4nv))
    A = (torch.randn(M, K, device=dev)*0.05).to(torch.float8_e4m3fn)
    B = (torch.randn(K, N, device=dev)*0.05).to(torch.float8_e4m3fn)
    C = torch.empty(M, N, device=dev, dtype=torch.float8_e4m3fn)
    grid = (M//128, N//128)
    return lambda: k[grid](A, B, C, M, N, K, BM=128, BN=128, BK=64)
f = {'fp8': bench_fp8, 'bf16': bench_bf16, 'triton': bench_triton}[lane]()
for _ in range(10): f()
torch.cuda.synchronize()
flops = 2.0*M*N*K
start = time.time(); marks = {}
while time.time() - start < 610:
    s = time.time(); it = 0
    while time.time() - s < 20:
        f(); it += 1
    torch.cuda.synchronize()
    tf = flops*it/((time.time()-s)*1e12)
    el = time.time() - start
    for mk in (0, 120, 240, 360, 480, 600):
        if el >= mk and str(mk) not in marks:
            marks[str(mk)] = round(tf, 2)
    if int(el) % 60 < 21: print(f'  {lane} t={el:.0f}s {tf:.1f} TF', flush=True)
print('MARKS ' + json.dumps(marks), flush=True)
'''
with open(os.path.expanduser('~/fp8codegen/throttle_child.py'), 'w') as f: f.write(CHILD)
res = {}
for lane in ('fp8', 'triton', 'bf16'):
    hb(f'lane {lane} start (10 min)')
    env = dict(os.environ); env['ROCR_VISIBLE_DEVICES'] = '0'; env['TENSILE_AUTO_GSU_ALGO'] = '1'
    p = subprocess.Popen([sys.executable, os.path.expanduser('~/fp8codegen/throttle_child.py'), lane],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, bufsize=1)
    marks = None
    for line in p.stdout:
        print(line, end='', flush=True)
        if line.startswith('MARKS '): marks = json.loads(line[6:])
    p.wait()
    res[lane] = marks
    hb(f'lane {lane} done: {marks}')
P = os.path.expanduser('~/fp8-2000-run-out/lane_throttle.json')
with open(P, 'w') as f: json.dump(res, f, indent=1)
print('RESULT ' + json.dumps(res), flush=True)
hb('DONE')
