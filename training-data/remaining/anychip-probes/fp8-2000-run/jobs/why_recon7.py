#!/usr/bin/env python3
import os
p = os.path.expanduser('~/fp8-hammer/fp8bench.cpp')
lines = open(p).read().splitlines()
for j in range(662, len(lines)):
    print(lines[j], flush=True)
print('DONE', flush=True)
