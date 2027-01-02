#!/usr/bin/env python3
"""WHY phase W1 — wave-3 #44: FP16 NT 128x128 hangs >240 s at K>=65536 on
rand/wide inputs; denorm inputs return rel-L2 = 1.0. Hunt: which solution(s)
hang, spin vs stall (GPU util during a hang), boundary K, input-class
bisection, denorm output structure. Every leg is a separate whybench
subprocess under a hard timeout so a hang kills only that leg."""
import os, subprocess, sys, time, json
BIN = os.path.expanduser('~/why-phase/whybench')
OUT = os.path.expanduser('~/fp8-2000-run-out/why_w1_hang.json')
os.makedirs(os.path.dirname(OUT), exist_ok=True)
results = []

def save():
    with open(OUT, 'w') as f:
        json.dump(results, f, indent=1)

def run_leg(args, timeout=60, gpu_sample=False):
    """Run whybench; return dict with status completed/timeout, stdout tail, gpu use if sampled."""
    p = subprocess.Popen([BIN] + args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True)
    gpu = None
    try:
        if gpu_sample:
            time.sleep(8)
            try:
                s = subprocess.run(['/opt/rocm/bin/rocm-smi', '--showuse'],
                                   capture_output=True, text=True, timeout=20)
                gpu = s.stdout[-400:]
            except Exception as e:
                gpu = f'sample failed: {e}'
        out, _ = p.communicate(timeout=None if not gpu_sample else None)
        return {'status': 'completed', 'rc': p.returncode, 'out': out, 'gpu': gpu}
    except Exception:
        pass
    # communicate with timeout handling: restart pattern — simpler: poll loop
    return {'status': 'error', 'out': '', 'gpu': gpu}

def run_timed(args, timeout=60, gpu_sample=False):
    p = subprocess.Popen([BIN] + args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True)
    gpu = None
    t0 = time.time()
    sampled = False
    while True:
        try:
            out, _ = p.communicate(timeout=2)
            return {'status': 'completed', 'rc': p.returncode, 'out': out,
                    'wall_s': round(time.time() - t0, 1), 'gpu': gpu}
        except subprocess.TimeoutExpired:
            if gpu_sample and not sampled and time.time() - t0 > 8:
                sampled = True
                try:
                    s = subprocess.run(['/opt/rocm/bin/rocm-smi', '--showuse'],
                                       capture_output=True, text=True, timeout=20)
                    gpu = s.stdout[-400:]
                except Exception as e:
                    gpu = f'sample failed: {e}'
            if time.time() - t0 > timeout:
                p.kill()
                try:
                    out, _ = p.communicate(timeout=10)
                except Exception:
                    out = ''
                return {'status': 'timeout', 'rc': None, 'out': out,
                        'wall_s': round(time.time() - t0, 1), 'gpu': gpu}

def device_health(tag):
    r = run_timed(['cands', 'fp16', 'TN', '128', '128', '1024'], timeout=120)
    ok = r['status'] == 'completed' and r['rc'] == 0
    print(f'DEVICE HEALTH {tag}: {"OK" if ok else "FAILED " + r["status"]}', flush=True)
    return ok

def leg(tag, args, timeout=60, gpu_sample=False):
    print('LEG', tag, ' '.join(args), flush=True)
    r = run_timed(args, timeout=timeout, gpu_sample=gpu_sample)
    rec = {'tag': tag, 'args': args, 'status': r['status'], 'wall_s': r.get('wall_s')}
    tail = [ln for ln in r['out'].splitlines() if ln.startswith('{') or 'MATMUL' in ln]
    rec['lines'] = tail[-4:]
    if r.get('gpu'):
        rec['gpu_sample'] = r['gpu']
    results.append(rec)
    save()
    print(' ->', r['status'], rec['lines'][-1][:220] if tail else '(no output lines)', flush=True)
    if r['status'] == 'timeout':
        if not device_health('after ' + tag):
            print('DEVICE UNHEALTHY — stopping W1 job', flush=True)
            save()
            sys.exit(0)
    return r

# 1) candidate list at the hang shape (dyadic fill completes per the record)
r = leg('cands-dyadic', ['cands', 'fp16', 'NT', '128', '128', '65536', '--fill', 'dyadic'], timeout=300)
cand_idx = []
for ln in r['out'].splitlines():
    if ln.startswith('{"mode":"cands"'):
        d = json.loads(ln)
        cand_idx = [c[0] for c in d['list']]
print('candidates:', cand_idx, flush=True)

# 2) per-candidate rand legs (cap 16), first hanging leg gets a GPU sample
hung = []
for i, idx in enumerate(cand_idx[:16]):
    rr = leg(f'rand-idx{idx}', ['runidx', 'fp16', 'NT', '128', '128', '65536', str(idx),
                                '--fill', 'rand'], timeout=60, gpu_sample=(i == 0))
    if rr['status'] == 'timeout':
        hung.append(idx)
print('HUNG candidates (rand):', hung, flush=True)

# 3) boundary K for the pick (idx -1) with rand
for k in [16384, 32768, 49152]:
    leg(f'pick-rand-K{k}', ['runidx', 'fp16', 'NT', '128', '128', str(k), '-1',
                            '--fill', 'rand'], timeout=60)

# 4) input-class bisection at K=65536 with the pick
for fill in ['floor', 'wide', 'mix10', 'mix50', 'denorm']:
    leg(f'pick-{fill}', ['runidx', 'fp16', 'NT', '128', '128', '65536', '-1',
                         '--fill', fill], timeout=60)

save()
print('WROTE', OUT, flush=True)
print('DONE', flush=True)
