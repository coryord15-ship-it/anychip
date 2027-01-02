#!/usr/bin/env python3
import os, glob, json
base = os.path.expanduser('~/rocm-pr16616-nt-validation-20261230')
dirs = sorted(glob.glob(base + '/wave3-results-*'))
print('result dirs:', [os.path.basename(d) for d in dirs], flush=True)
for d in dirs:
    env = os.path.join(d, 'environment.txt')
    if os.path.exists(env):
        txt = open(env).read()
        keep = [ln for ln in txt.splitlines() if any(k in ln.lower() for k in
                ('prefix', 'stack', 'ld_library', 'tensile', 'rocm', 'version', 'git'))]
        print(os.path.basename(d), 'ENV:', ' | '.join(keep)[:500], flush=True)
    for jf in sorted(glob.glob(d + '/*.jsonl')) + sorted(glob.glob(d + '/*.json')):
        try:
            lines = open(jf).read().splitlines()
        except Exception:
            continue
        for ln in lines:
            try:
                r = json.loads(ln)
            except Exception:
                continue
            if r.get('phase') in ('44', '44s') and r.get('dtype') == 'fp16':
                print(os.path.basename(d), os.path.basename(jf),
                      'K=', r.get('K'), 'class=', r.get('input_class'),
                      'rel=', r.get('rel_l2'), 'err=', r.get('error'), flush=True)
print('DONE', flush=True)
