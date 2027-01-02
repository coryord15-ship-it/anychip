#!/usr/bin/env python3
import os, subprocess
for f in ('~/fp8-state/statebench.cpp', '~/fp8-hammer/fp8bench.cpp'):
    p = os.path.expanduser(f)
    n = sum(1 for _ in open(p))
    print(f, 'lines', n, flush=True)
    out = subprocess.run(['grep', '-n', '-E', 'strcmp|mode ==|else if', p],
                         capture_output=True, text=True).stdout
    print(out[:3500], flush=True)
print('DONE', flush=True)
