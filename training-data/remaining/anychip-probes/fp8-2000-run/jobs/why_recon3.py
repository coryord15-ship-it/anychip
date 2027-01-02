#!/usr/bin/env python3
import os, subprocess
p = os.path.expanduser('~/fp8-hammer/fp8bench.cpp')
lines = open(p).read().splitlines()
hits = [i for i, l in enumerate(lines) if 'Heuristic' in l or 'solutionIndex' in l
        or 'algo.index' in l or '.index' in l or 'GetAttribute' in l]
print('hit lines:', hits, flush=True)
shown = set()
for h in hits:
    for j in range(max(0, h - 6), min(len(lines), h + 8)):
        if j not in shown:
            shown.add(j)
            print(f'{j+1}: {lines[j]}', flush=True)
print('DONE', flush=True)
