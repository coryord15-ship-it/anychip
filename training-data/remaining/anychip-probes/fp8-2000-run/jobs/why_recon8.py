#!/usr/bin/env python3
import os, re
p = os.path.expanduser('~/fp8-hammer/fp8bench.cpp')
lines = open(p).read().splitlines()
start = next(i for i, l in enumerate(lines) if 'dispatch' in l and ('static' in l or 'int ' in l))
print('dispatch at line', start + 1, flush=True)
for j in range(start, min(start + 62, len(lines))):
    print(lines[j], flush=True)
print('DONE', flush=True)
