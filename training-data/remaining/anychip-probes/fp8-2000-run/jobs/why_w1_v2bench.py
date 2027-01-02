#!/usr/bin/env python3
"""WHY phase W1 — run the ORIGINAL wave2_bench_v2 binary on the exact #44
cells, wall-time scaling vs K, with a GPU-util sample during the wait.
Separates host-side cost (fill/refCheck) from a GPU kernel hang."""
import os, subprocess, time, glob, json
OUT = os.path.expanduser('~/fp8-2000-run-out/why_w1_v2bench.json')
results = []
cands = glob.glob(os.path.expanduser('~/rocm-pr16616-nt-validation-20261230/wave2_bench_v2')) + \
        glob.glob(os.path.expanduser('~/wave2_bench_v2')) + \
        glob.glob(os.path.expanduser('~/*/wave2_bench_v2'))
print('binary candidates:', cands, flush=True)
if not cands:
    print('NO BINARY FOUND', flush=True)
    print('DONE', flush=True)
    raise SystemExit
BIN = cands[0]
ENV = dict(os.environ)
ENV['LD_LIBRARY_PATH'] = '/opt/rocm/lib:' + ENV.get('LD_LIBRARY_PATH', '')
ENV['TENSILE_AUTO_GSU_ALGO'] = '1'
ENV.pop('HIPBLASLT_TENSILE_LIBPATH', None)

def cell(line, timeout=300):
    print('CELL', line, 'timeout', timeout, flush=True)
    p = subprocess.Popen([BIN], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, env=ENV, text=True)
    t0 = time.time()
    gpu = None
    try:
        p.stdin.write(line + '\n')
        p.stdin.flush()
    except Exception as e:
        print('write failed', e, flush=True)
    import select
    buf = ''
    status = 'timeout'
    while time.time() - t0 < timeout:
        r, _, _ = select.select([p.stdout], [], [], 5)
        if r:
            chunk = os.read(p.stdout.fileno(), 65536)
            if not chunk:
                status = 'died'
                break
            buf += chunk.decode('utf8', 'replace')
            if '{' in buf:
                status = 'completed'
                break
        if gpu is None and time.time() - t0 > 10:
            try:
                s = subprocess.run(['/opt/rocm/bin/rocm-smi', '--showuse'],
                                   capture_output=True, text=True, timeout=20)
                gpu = s.stdout[-300:]
            except Exception as e:
                gpu = f'sample failed: {e}'
    wall = round(time.time() - t0, 1)
    try:
        p.kill()
    except Exception:
        pass
    rec = {'cell': line, 'status': status, 'wall_s': wall,
           'out': buf.strip()[:400], 'gpu': gpu}
    results.append(rec)
    with open(OUT, 'w') as f:
        json.dump(results, f, indent=1)
    print(' ->', status, wall, 's |', rec['out'][:200], flush=True)
    if gpu:
        print(' GPU during wait:', gpu.replace('\n', ' | ')[:300], flush=True)
    return rec

# scaling series for the rand class, then the other classes at 65536
cell('35r fp16 NT 128 128 4096', 300)
cell('35r fp16 NT 128 128 16384', 300)
cell('35r fp16 NT 128 128 32768', 300)
cell('35r fp16 NT 128 128 65536', 300)
cell('35d fp16 NT 128 128 65536', 300)
cell('35f fp16 NT 128 128 65536', 300)
print('WROTE', OUT, flush=True)
print('DONE', flush=True)
