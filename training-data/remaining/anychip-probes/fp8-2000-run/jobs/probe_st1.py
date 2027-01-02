#!/usr/bin/env python3
import os, glob, json, time
jobs = sorted(glob.glob(os.path.expanduser('~/joe-link/jobs/*')), key=os.path.getmtime)
for j in jobs[-4:]:
    print('JOBDIR', os.path.basename(j), flush=True)
    o = os.path.join(j, 'output.txt')
    if os.path.exists(o):
        print(open(o).read()[-600:], flush=True)
p = os.path.expanduser('~/fp8-2000-run-out/serve_torch1.json')
print('serve_torch1.json exists:', os.path.exists(p), flush=True)
if os.path.exists(p):
    d = json.load(open(p))
    print('legs:', {k: (list(v)[:6] if isinstance(v, dict) else v) for k, v in d.items()}, flush=True)
print('DONE', flush=True)
