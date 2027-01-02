#!/usr/bin/env python3
"""WHY phase session 2 — W5: cold first GEMM 34x warm (wave-4 #10).
Fresh-process arms separating the candidate causes:
  stage timing inside each process: import / first alloc / first tiny
  GEMM / target alloc+fill / first target GEMM / second target GEMM.
  V1 = tiny GEMM before target alloc; V2 = target alloc+fill first.
  CACHE arm pre-reads the torch/ROCm/Tensile library files (page cache)
  before the child starts. drop_caches attempted before every run.
  rocm-smi clock/power sampled around each run."""
import os, subprocess, json, statistics, glob
VENV = os.path.expanduser('~/torch211-venv/bin/python')
OUT = os.path.expanduser('~/fp8-2000-run-out/why2_w5.json')
D = os.path.expanduser('~/why-phase')
os.makedirs(D, exist_ok=True)
CHILD = os.path.join(D, 'w5_child.py')
CHILD_SRC = r'''
import sys, time, json
variant = sys.argv[1]
t0 = time.perf_counter()
import torch
t_import = time.perf_counter() - t0
dev = 'cuda'
res = {'variant': variant, 'torch': torch.__version__}
def wall(fn):
    s = time.perf_counter(); fn(); torch.cuda.synchronize()
    return time.perf_counter() - s
t = time.perf_counter(); x = torch.empty(256 * 1024, device=dev); x.fill_(1.0)
torch.cuda.synchronize(); res['t_alloc_small'] = time.perf_counter() - t
A = B = None
def tiny():
    a = torch.randn(128, 128, device=dev, dtype=torch.bfloat16)
    b = torch.randn(128, 128, device=dev, dtype=torch.bfloat16)
    return torch.mm(a, b)
def alloc_target():
    global A, B
    A = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
    B = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
if variant == 'V1':
    res['t_tiny_gemm'] = wall(tiny)
    res['t_alloc_target'] = wall(alloc_target)
else:
    res['t_alloc_target'] = wall(alloc_target)
    res['t_tiny_gemm'] = wall(tiny)
res['t_target1'] = wall(lambda: torch.mm(A, B))
res['t_target2'] = wall(lambda: torch.mm(A, B))
res['t_target3'] = wall(lambda: torch.mm(A, B))
res['t_import'] = t_import
print('RESULT ' + json.dumps(res), flush=True)
'''
open(CHILD, 'w').write(CHILD_SRC)
results = []

def drop_caches():
    r = subprocess.run('sync; echo 3 > /proc/sys/vm/drop_caches 2>/dev/null; echo rc=$?',
                       shell=True, capture_output=True, text=True)
    return 'rc=0' in r.stdout

def smi():
    try:
        r = subprocess.run(['rocm-smi', '--showclocks', '--showpower'],
                           capture_output=True, text=True, timeout=30)
        keep = [ln.strip() for ln in (r.stdout + r.stderr).splitlines()
                if any(k in ln for k in ('sclk', 'mclk', 'Power', 'power'))]
        return ' ; '.join(keep)[:300]
    except Exception as e:
        return f'smi fail: {e}'

def prewarm_cache():
    pats = [os.path.expanduser('~/torch211-venv/lib/python*/site-packages/torch/lib/*.so'),
            '/opt/rocm/lib/libhipblaslt*', '/opt/rocm/lib/librocblas*',
            '/opt/rocm/lib/hipblaslt/*', '/opt/rocm/lib/rocblas/*']
    files = []
    for p in pats:
        files += glob.glob(p)
    files = [f for f in files if os.path.isfile(f)]
    tot = 0
    for f in files:
        try:
            with open(f, 'rb') as fh:
                while fh.read(1 << 22):
                    pass
            tot += os.path.getsize(f)
        except Exception:
            pass
    return len(files), tot

dc_ok = drop_caches()
print(f'drop_caches permitted: {dc_ok}', flush=True)
print('smi at start:', smi(), flush=True)
ARMS = [('COLD-V1', 'V1', False), ('CACHE-V1', 'V1', True), ('COLD-V2', 'V2', False)]
for arm, variant, cache in ARMS:
    for rep in range(3):
        dc = drop_caches()
        pw = prewarm_cache() if cache else None
        r = subprocess.run([VENV, CHILD, variant], capture_output=True, text=True, timeout=1200)
        line = next((ln for ln in r.stdout.splitlines() if ln.startswith('RESULT ')), None)
        if line:
            d = json.loads(line[7:])
            d['arm'] = arm; d['rep'] = rep; d['drop_caches'] = dc; d['prewarm'] = pw
            results.append(d)
            print(f"{arm} rep{rep}: import {d['t_import']:.2f}s alloc_small {d['t_alloc_small']*1e3:.1f}ms "
                  f"tiny {d['t_tiny_gemm']*1e3:.1f}ms alloc_tgt {d['t_alloc_target']*1e3:.1f}ms "
                  f"tgt1 {d['t_target1']*1e3:.1f}ms tgt2 {d['t_target2']*1e3:.1f}ms tgt3 {d['t_target3']*1e3:.1f}ms "
                  f"(drop={dc})", flush=True)
        else:
            print(f'{arm} rep{rep}: CHILD FAILED', r.stdout[-300:], r.stderr[-500:], flush=True)
        with open(OUT, 'w') as f:
            json.dump(results, f, indent=1)
print('smi at end:', smi(), flush=True)
for arm, _, _ in ARMS:
    rows = [d for d in results if d['arm'] == arm]
    if rows:
        med = {k: round(statistics.median([d[k] for d in rows]), 4)
               for k in ('t_import', 't_tiny_gemm', 't_alloc_target', 't_target1', 't_target2')}
        print(f'MEDIAN {arm}: {med}', flush=True)
print('WROTE', OUT, flush=True)
print('DONE', flush=True)
