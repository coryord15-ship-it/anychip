#!/usr/bin/env python3
"""WHY phase W1 replication legs — rebuild whybench (with --dout half) and run
the wave-3 bench v2's exact cell shape: fp16 NT 128x128 K=65536, heuristic
want=1, ws allowance 32 MiB, FP16 output. Bisect dout on/off."""
import os, subprocess, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))) if False else None
BIN = os.path.expanduser('~/why-phase/whybench')
OUT = os.path.expanduser('~/fp8-2000-run-out/why_w1_replica.json')
results = []

def run_timed(args, timeout=90):
    p = subprocess.Popen([BIN] + args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    t0 = time.time()
    try:
        out, _ = p.communicate(timeout=timeout)
        return {'status': 'completed', 'rc': p.returncode, 'out': out, 'wall_s': round(time.time() - t0, 1)}
    except subprocess.TimeoutExpired:
        p.kill()
        try:
            out, _ = p.communicate(timeout=10)
        except Exception:
            out = ''
        return {'status': 'timeout', 'rc': None, 'out': out, 'wall_s': round(time.time() - t0, 1)}

def leg(tag, args, timeout=90):
    print('LEG', tag, ' '.join(args), flush=True)
    r = run_timed(args, timeout)
    tail = [ln for ln in r['out'].splitlines() if ln.startswith('{') or 'MATMUL' in ln]
    results.append({'tag': tag, 'args': args, 'status': r['status'], 'wall_s': r['wall_s'], 'lines': tail[-4:]})
    with open(OUT, 'w') as f:
        json.dump(results, f, indent=1)
    print(' ->', r['status'], tail[-1][:220] if tail else '(no output)', flush=True)
    return r

# rebuild first (build module is a separate submitted job; here just check binary exists)
print('binary exists:', os.path.exists(BIN), flush=True)
base = ['runidx', 'fp16', 'NT', '128', '128', '65536', '-1']
leg('v2-replica-rand-halfout', base + ['--fill', 'rand', '--dout', 'half', '--want', '1', '--ws', '32'])
leg('rand-f32out-want1', base + ['--fill', 'rand', '--dout', 'f32', '--want', '1', '--ws', '32'])
leg('v2-replica-denorm-halfout', base + ['--fill', 'denorm', '--dout', 'half', '--want', '1', '--ws', '32'])
leg('v2-replica-floor-halfout', base + ['--fill', 'floor', '--dout', 'half', '--want', '1', '--ws', '32'])
leg('v2-replica-wide-halfout', base + ['--fill', 'wide', '--dout', 'half', '--want', '1', '--ws', '32'])
print('WROTE', OUT, flush=True)
print('DONE', flush=True)
