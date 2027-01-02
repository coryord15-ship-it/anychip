#!/usr/bin/env python3
import os, glob, json
base = os.path.expanduser('~/rocm-pr16616-nt-validation-20261230')
for d in sorted(glob.glob(base + '/wave3-results-*')):
    for jf in sorted(glob.glob(d + '/*.jsonl')):
        n = 0
        for ln in open(jf):
            try:
                r = json.loads(ln)
            except Exception:
                continue
            n += 1
            if r.get('error'):
                print(os.path.basename(d), 'phase=', r.get('phase'), 'class=', r.get('input_class'),
                      'keys=', sorted(r.keys()), 'err=', r.get('error'), flush=True)
        print(os.path.basename(d), os.path.basename(jf), 'total rows:', n, flush=True)
    env = os.path.join(d, 'environment.txt')
    if os.path.exists(env):
        for ln in open(env):
            if any(k in ln for k in ('LIBPATH', 'LD_LIBRARY', 'prefix', 'PREFIX', 'stack', 'STACK', 'libpath')):
                print(os.path.basename(d), 'ENVLINE:', ln.strip()[:220], flush=True)
print('DONE', flush=True)
