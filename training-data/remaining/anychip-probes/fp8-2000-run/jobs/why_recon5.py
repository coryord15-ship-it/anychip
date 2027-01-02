#!/usr/bin/env python3
import os, sys
p = os.path.expanduser('~/fp8-hammer/fp8bench.cpp')
lines = open(p).read().splitlines()
a, b = 111, 240
for j in range(a - 1, min(b, len(lines))):
    print(f'{lines[j]}', flush=True)
print('DONE', flush=True)
