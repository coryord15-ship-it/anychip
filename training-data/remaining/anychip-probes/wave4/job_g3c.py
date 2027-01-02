import subprocess, threading, time, os, sys, json
_stop = False
def heartbeat():
    t0 = time.time()
    while not _stop:
        time.sleep(30); print(f"[hb {int(time.time()-t0)}s]", flush=True)
threading.Thread(target=heartbeat, daemon=True).start()
HOME = os.path.expanduser("~")
OUT = os.path.join(HOME, "wave4-results-g3c"); os.makedirs(OUT, exist_ok=True)
WORK = os.path.join(HOME, "wave4", "g3"); os.makedirs(WORK, exist_ok=True)
jf = open(OUT + '/results.jsonl', 'w')
def emit(row):
    jf.write(json.dumps(row) + '\n'); jf.flush()
    print('[%s] %s' % (time.strftime('%H:%M:%S'), row), flush=True)
for l in open(os.path.expanduser('~/wave4-results-g3/results.jsonl')):
    r = json.loads(l)
    if r.get('phase') in ('p4', 'p4t') and (r.get('path', '').startswith('int8') or r.get('path') in ('bf16', 'fp16')):
        emit({'from_g3': True, **r})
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
g = torch.Generator(device=0).manual_seed(20261231)
for (M, N, K) in ((2048, 2048, 4096), (4096, 4096, 4096), (1024, 4096, 16384)):
    A = torch.randn(M, K, device=0, dtype=torch.float32, generator=g)
    W = torch.randn(N, K, device=0, dtype=torch.float32, generator=g) * 0.1
    for nm, dtq in (('fp8e4m3', torch.float8_e4m3fn), ('fp8e5m2', torch.float8_e5m2)):
        sa = A.abs().max() / 448.0; sw = W.abs().max() / 448.0
        Aq = (A / sa).to(dtq); Wq = (W / sw).to(dtq)
        Wt = Wq.t()
        try:
            t = bench(lambda: torch._scaled_mm(Aq, Wt, scale_a=sa, scale_b=sw, out_dtype=torch.bfloat16))
            tf = 2 * M * N * K / (t / 1e3) / 1e12
            emit({'phase': 'p8fp8', 'M': M, 'N': N, 'K': K, 'path': nm, 'ms': round(t, 4), 'tf': round(tf, 1)})
        except Exception as ex:
            emit({'phase': 'p8fp8', 'M': M, 'N': N, 'K': K, 'path': nm, 'error': str(ex)[:160]})
    Ab = A.to(torch.bfloat16); Btb = W.t().contiguous().to(torch.bfloat16)
    t = bench(lambda: torch.mm(Ab, Btb))
    emit({'phase': 'p8fp8', 'M': M, 'N': N, 'K': K, 'path': 'bf16_ref', 'ms': round(t, 4),
          'tf': round(2 * M * N * K / (t / 1e3) / 1e12, 1)})
    del A, W
    torch.cuda.empty_cache()
print("TORCH_PART_DONE", flush=True)
'''
tp = os.path.join(WORK, 'g3c_torch.py')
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
print('G3C DONE', flush=True)
_stop = True
