import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""WHY session 2: W27 (fresh-stream-pair first-use cost) + W29 (event
window inflation behind a queue). One torch job, results to JSON."""
import time, json
import torch
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
assert '9070' in torch.cuda.get_device_name(0)
OUT = os.path.expanduser('~/fp8-2000-run-out')
res = {}
torch.cuda.init()
A = torch.randn(2048, 4096, device='cuda', dtype=torch.bfloat16)
B = torch.randn(4096, 2048, device='cuda', dtype=torch.bfloat16)
X = torch.randn(64 * 1024 * 1024, device='cuda', dtype=torch.bfloat16)
Y = torch.randn(64 * 1024 * 1024, device='cuda', dtype=torch.bfloat16)
# warm library thoroughly on the legacy stream
for _ in range(5): torch.mm(A, B)
torch.cuda.synchronize()

def timed_pair(streams, fn, pretouch=False):
    """Run fn(s) once on each of two streams concurrently-ish (launch both,
    then sync); return (event ms on s0, event ms on s1, host wall ms)."""
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in streams]
    if pretouch:
        for s in streams:
            with torch.cuda.stream(s):
                _ = torch.empty(2048, 2048, device='cuda', dtype=torch.bfloat16)
        torch.cuda.synchronize()
    wall = time.perf_counter()
    for i, s in enumerate(streams):
        with torch.cuda.stream(s):
            ev[i][0].record()
            fn(s)
            ev[i][1].record()
    torch.cuda.synchronize()
    wall = (time.perf_counter() - wall) * 1000
    return [ev[i][0].elapsed_time(ev[i][1]) for i in range(2)], wall

def gemm_fn(s):
    torch.mm(A, B)
def add_fn(s):
    torch.add(X, Y, out=X)

w27 = {}
# (a) fresh pair per rep
r = [timed_pair([torch.cuda.Stream(), torch.cuda.Stream()], gemm_fn) for _ in range(5)]
w27['fresh_pair_gemm'] = {'ev': [[round(a, 3), round(b, 3)] for a, b in [x[0] for x in r]], 'wall': [round(x[1], 3) for x in r]}
# (b) pre-created pair
pair = [torch.cuda.Stream(), torch.cuda.Stream()]
for _ in range(2): timed_pair(pair, gemm_fn)
r = [timed_pair(pair, gemm_fn) for _ in range(3)]
w27['precreated_pair_gemm'] = {'ev': [[round(a, 3), round(b, 3)] for a, b in [x[0] for x in r]], 'wall': [round(x[1], 3) for x in r]}
# (c) fresh pair + allocator pre-touch
r = [timed_pair([torch.cuda.Stream(), torch.cuda.Stream()], gemm_fn, pretouch=True) for _ in range(3)]
w27['fresh_pair_pretouch'] = {'ev': [[round(a, 3), round(b, 3)] for a, b in [x[0] for x in r]], 'wall': [round(x[1], 3) for x in r]}
# (d) fresh pair, non-GEMM kernel
r = [timed_pair([torch.cuda.Stream(), torch.cuda.Stream()], add_fn) for _ in range(3)]
w27['fresh_pair_add'] = {'ev': [[round(a, 3), round(b, 3)] for a, b in [x[0] for x in r]], 'wall': [round(x[1], 3) for x in r]}
# (e) fresh pair, GEMMs launched sequentially (sync between)
def seq_pair():
    ss = [torch.cuda.Stream(), torch.cuda.Stream()]
    tot = []
    wall = time.perf_counter()
    for s in ss:
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(s):
            e0.record(); torch.mm(A, B); e1.record()
        torch.cuda.synchronize()
        tot.append(e0.elapsed_time(e1))
    return tot, (time.perf_counter() - wall) * 1000
r = [seq_pair() for _ in range(3)]
w27['fresh_pair_sequential'] = {'ev': [[round(a, 3), round(b, 3)] for a, b in [x[0] for x in r]], 'wall': [round(x[1], 3) for x in r]}
# (f) single fresh stream solo (control from #567: normal)
def solo():
    s = torch.cuda.Stream()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(s):
        e0.record(); torch.mm(A, B); e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1)
w27['fresh_solo'] = [round(solo(), 3) for _ in range(3)]
res['w27'] = w27
hb(f'W27: {json.dumps(w27)[:600]}')

# ---------------- W29 ----------------
A8 = torch.randn(1024, 1024, device='cuda').to(torch.float8_e4m3fn)
B8 = torch.randn(1024, 1024, device='cuda').to(torch.float8_e4m3fn).t().contiguous().t()
sa = torch.tensor([0.01], device='cuda'); sb = torch.tensor([0.01], device='cuda')
def fp8_call():
    return torch._scaled_mm(A8, B8, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
def bf16_call():
    return torch.mm(A, B)
for _ in range(5): fp8_call()
torch.cuda.synchronize()
w29 = {}
for qfmt, qfn in (('bf16', bf16_call), ('fp8', fp8_call)):
    for depth in (0, 1, 5, 10, 20):
        rows = []
        for rep in range(3):
            torch.cuda.synchronize()
            wall = time.perf_counter()
            for _ in range(depth): qfn()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); fp8_call(); e1.record()
            torch.cuda.synchronize()
            rows.append({'ev_ms': round(e0.elapsed_time(e1), 4), 'wall_ms': round((time.perf_counter() - wall) * 1000, 3)})
        w29[f'{qfmt}_q{depth}'] = rows
    hb(f'W29 {qfmt} done')
# sync-arm: queue, sync, then timed call alone (control from #595)
rows = []
for rep in range(3):
    for _ in range(10): bf16_call()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record(); fp8_call(); e1.record(); torch.cuda.synchronize()
    rows.append({'ev_ms': round(e0.elapsed_time(e1), 4)})
w29['bf16_q10_sync_arm'] = rows
res['w29'] = w29
hb(f'W29: {json.dumps(w29)[:500]}')
with open(f'{OUT}/why2_w27w29.json', 'w') as fh: json.dump(res, fh, indent=1)
hb('WROTE why2_w27w29.json')
print('DONE')
