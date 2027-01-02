#!/usr/bin/env python3
"""WHY phase W1 — process-history test. (A) fresh process + explicit
HIPBLASLT_TENSILE_LIBPATH, single cell. (B) one persistent v2 bench process
fed a heavy sequence ending in the fp16 rand K=65536 cell, GPU sampled
during any long wait."""
import os, subprocess, time, select, json
BIN = os.path.expanduser('~/rocm-pr16616-nt-validation-20261230/wave2_bench_v2')
OUT = os.path.expanduser('~/fp8-2000-run-out/why_w1_seqtest.json')
results = []

def mk_env(libpath=True):
    e = dict(os.environ)
    e['LD_LIBRARY_PATH'] = '/opt/rocm/lib:' + e.get('LD_LIBRARY_PATH', '')
    e['TENSILE_AUTO_GSU_ALGO'] = '1'
    if libpath:
        e['HIPBLASLT_TENSILE_LIBPATH'] = '/opt/rocm/lib/hipblaslt/library/gfx1201'
    else:
        e.pop('HIPBLASLT_TENSILE_LIBPATH', None)
    return e

def read_json_line(p, timeout, t0, sample_gpu=True):
    buf = ''
    gpu = None
    while time.time() - t0 < timeout:
        r, _, _ = select.select([p.stdout], [], [], 5)
        if r:
            chunk = os.read(p.stdout.fileno(), 65536)
            if not chunk:
                return 'died', buf, gpu
            buf += chunk.decode('utf8', 'replace')
            if '{' in buf:
                return 'completed', buf, gpu
        if sample_gpu and gpu is None and time.time() - t0 > 15:
            try:
                s = subprocess.run(['/opt/rocm/bin/rocm-smi', '--showuse'],
                                   capture_output=True, text=True, timeout=20)
                gpu = s.stdout[-300:]
            except Exception as ex:
                gpu = f'sample failed: {ex}'
    return 'timeout', buf, gpu

# (A) fresh process, LIBPATH set
print('TEST A: fresh + LIBPATH, 35r fp16 NT 128 128 65536', flush=True)
p = subprocess.Popen([BIN], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     stderr=subprocess.DEVNULL, env=mk_env(True), text=True)
p.stdin.write('35r fp16 NT 128 128 65536\n'); p.stdin.flush()
st, buf, gpu = read_json_line(p, 240, time.time())
print(' ->', st, '|', buf[buf.find('{'):][:200] if '{' in buf else '(no json)', flush=True)
results.append({'test': 'A', 'status': st})
try: p.kill()
except Exception: pass

# (B) persistent sequence
print('TEST B: persistent process sequence', flush=True)
p = subprocess.Popen([BIN], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     stderr=subprocess.DEVNULL, env=mk_env(True), text=True)
seq = [
    ('35r bf16 NT 128 128 1048576', 600),
    ('35w bf16 NT 128 128 1048576', 600),
    ('35r fp16 NT 128 128 4096', 240),
    ('35r fp16 NT 128 128 65536', 240),
    ('35f fp16 NT 128 128 65536', 240),
]
for line, to in seq:
    print(' CELL', line, flush=True)
    t0 = time.time()
    try:
        p.stdin.write(line + '\n'); p.stdin.flush()
    except Exception as ex:
        print('  write failed:', ex, flush=True)
        results.append({'test': 'B', 'cell': line, 'status': 'write_failed'})
        break
    st, buf, gpu = read_json_line(p, to, t0)
    wall = round(time.time() - t0, 1)
    js = buf[buf.find('{'):][:200] if '{' in buf else '(no json)'
    print('  ->', st, wall, 's |', js, flush=True)
    if gpu:
        print('  GPU during wait:', gpu.replace('\n', ' | ')[:280], flush=True)
    results.append({'test': 'B', 'cell': line, 'status': st, 'wall_s': wall, 'gpu': gpu})
    if st != 'completed':
        break
try: p.kill()
except Exception: pass
with open(OUT, 'w') as f:
    json.dump(results, f, indent=1)
print('WROTE', OUT, flush=True)
print('DONE', flush=True)
