#!/usr/bin/env python3
"""WHY phase W1 — confirm today's v2-bench denorm + wide rows (pick idx, rel_l2)."""
import os, subprocess, time, select
BIN = os.path.expanduser('~/rocm-pr16616-nt-validation-20261230/wave2_bench_v2')
e = dict(os.environ)
e['LD_LIBRARY_PATH'] = '/opt/rocm/lib:' + e.get('LD_LIBRARY_PATH', '')
e['TENSILE_AUTO_GSU_ALGO'] = '1'
e['HIPBLASLT_TENSILE_LIBPATH'] = '/opt/rocm/lib/hipblaslt/library/gfx1201'
p = subprocess.Popen([BIN], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     stderr=subprocess.DEVNULL, env=e, text=True)

def ask(line, timeout=240):
    p.stdin.write(line + '\n'); p.stdin.flush()
    buf = ''
    t0 = time.time()
    while time.time() - t0 < timeout:
        r, _, _ = select.select([p.stdout], [], [], 5)
        if r:
            chunk = os.read(p.stdout.fileno(), 65536)
            if not chunk:
                return 'died', buf
            buf += chunk.decode('utf8', 'replace')
            if '{' in buf:
                return f'completed {round(time.time()-t0,1)}s', buf[buf.find('{'):].strip()
    return 'timeout', buf

for line in ['35d fp16 NT 128 128 65536', '35w fp16 NT 128 128 65536',
             '35d fp16 NT 128 128 4096']:
    st, out = ask(line)
    print(line, '->', st, '|', out[:260], flush=True)
try: p.kill()
except Exception: pass
print('DONE', flush=True)
