#!/usr/bin/env python3
import os
p = os.path.expanduser('~/fp8-hammer/fp8bench.cpp')
lines = open(p).read().splitlines()
for i, l in enumerate(lines):
    if 'int main' in l or 'argv[1]' in l or 'usage' in l.lower():
        print(f'{i+1}: {l}', flush=True)
print('--- Prob class region ---', flush=True)
for i, l in enumerate(lines):
    if 'struct Prob' in l or 'class Prob' in l:
        print('Prob starts at line', i + 1, flush=True)
print('DONE', flush=True)
