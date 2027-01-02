import subprocess, threading, time, os, sys, json

_stop = False
def heartbeat():
    t0 = time.time()
    while not _stop:
        time.sleep(30); print(f"[hb {int(time.time()-t0)}s]", flush=True)
threading.Thread(target=heartbeat, daemon=True).start()

HOME = os.path.expanduser("~")
OUT = os.path.join(HOME, "wave4-results-g3b"); os.makedirs(OUT, exist_ok=True)
WORK = os.path.join(HOME, "wave4", "g3"); os.makedirs(WORK, exist_ok=True)
jf = open(OUT + '/results.jsonl', 'w')
def emit(row):
    jf.write(json.dumps(row) + '\n'); jf.flush()
    print('[%s] %s' % (time.strftime('%H:%M:%S'), row), flush=True)

# print the p19 rows recorded by G3
for l in open(os.path.expanduser('~/wave4-results-g3/results.jsonl')):
    r = json.loads(l)
    if r.get('phase') == 'p19': emit({'from_g3': True, **r})

TORCH_PART = r'''
import torch, time, json
def emit(row): print("ROWJSON " + json.dumps(row), flush=True)
torch.cuda.set_device(0)
def bench(fn, warmup=5, rounds=15):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(rounds):
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    ts.sort(); return ts[len(ts) // 2]
def rel_l2(x, ref):
    return ((x.double() - ref.double()).norm() / ref.double().norm()).item()
g = torch.Generator(device=0).manual_seed(20261231)

# --- _int_mm correctness probe (small) ---
A = torch.randint(-50, 50, (64, 256), device=0, dtype=torch.int8)
B = torch.randint(-50, 50, (256, 128), device=0, dtype=torch.int8)
ref = A.float() @ B.float()
for nm, arg in (('Bi_as_is', B), ('Bi_t_view', B.t().t()), ('Bi_colmajor', B.t().contiguous().t())):
    try:
        out = torch._int_mm(A, arg).float()
        emit({'phase': 'intmm_probe', 'variant': nm, 'max_abs_vs_ref': (out - ref).abs().max().item()})
    except Exception as ex:
        emit({'phase': 'intmm_probe', 'variant': nm, 'error': str(ex)[:140]})

# --- fp8 scaled_mm correct form: A (M,K) row-major, weight W (N,K) row-major, pass W.t() ---
def fp8_path(A, Bkn, dtq):
    # A: (M,K) fp32 activations; Bkn: (K,N) fp32 weights -> W = Bkn.t() is (N,K)
    W = Bkn.t().contiguous()
    sa = A.abs().max() / 448.0
    sw = W.abs().max() / 448.0
    Aq = (A / sa).to(dtq)
    Wq = (W / sw).to(dtq)
    return torch._scaled_mm(Aq, Wq.t(), scale_a=sa, scale_b=sw, out_dtype=torch.float32)

for (M, N, K) in ((1024, 4096, 4096), (1024, 4096, 16384), (4096, 4096, 4096)):
    for dist in ('gauss', 'outlier'):
        if K == 4096 and M == 4096 and dist == 'outlier': continue
        A = torch.randn(M, K, device=0, dtype=torch.float32, generator=g)
        if dist == 'outlier': A[:, ::97] *= 20.0
        B = torch.randn(K, N, device=0, dtype=torch.float32, generator=g) * 0.1
        ref = A @ B
        for nm, dtq in (('fp8e4m3', torch.float8_e4m3fn), ('fp8e5m2', torch.float8_e5m2)):
            try:
                out = fp8_path(A, B, dtq)
                emit({'phase': 'p4fix', 'M': M, 'N': N, 'K': K, 'dist': dist, 'path': nm,
                      'rel_l2': round(rel_l2(out, ref), 6)})
                t = bench(lambda: fp8_path(A, B, dtq))
                emit({'phase': 'p4fix_t', 'M': M, 'N': N, 'K': K, 'dist': dist, 'path': nm, 'ms': round(t, 4)})
            except Exception as ex:
                emit({'phase': 'p4fix', 'M': M, 'N': N, 'K': K, 'dist': dist, 'path': nm, 'error': str(ex)[:160]})
        del A, B, ref
        torch.cuda.empty_cache()

# --- BSR method-form attempt ---
try:
    B = torch.randn(4096, 4096, device=0, dtype=torch.float32, generator=g)
    B[:, ::3] = 0
    Bsr = B.to_sparse_bsr(blocksize=(32, 32))
    A = torch.randn(1024, 4096, device=0, dtype=torch.float32, generator=g)
    t = bench(lambda: torch.mm(A, Bsr))
    emit({'phase': 'p5bsr', 'path': 'to_sparse_bsr+mm', 'ms': round(t, 4)})
except Exception as ex:
    emit({'phase': 'p5bsr', 'path': 'to_sparse_bsr+mm', 'error': str(ex)[:200]})
print("TORCH_PART_DONE", flush=True)
'''
tp = os.path.join(WORK, 'g3b_torch.py')
open(tp, 'w').write(TORCH_PART)
pr = subprocess.Popen([os.path.expanduser('~/torch211-venv/bin/python'), tp],
                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in pr.stdout:
    line = line.rstrip()
    if line.startswith('ROWJSON '): emit(json.loads(line[8:]))
    else: print('[torch] ' + line, flush=True)
pr.wait()
emit({'phase': 'torch_part_exit', 'rc': pr.returncode})
jf.close()
print('G3B DONE', flush=True)
_stop = True
