#!/usr/bin/env python3
import os, re
for f in ('~/fp8-state/statebench.cpp', '~/fp8-hammer/fp8bench.cpp'):
    p = os.path.expanduser(f)
    src = open(p).read()
    m = re.search(r'enum\s+(?:class\s+)?DT\s*\{[^}]*\}', src)
    print(f, 'DT:', m.group(0) if m else 'not found', flush=True)
    for pat in ('HIP_R_16F', 'HIP_R_32F', 'HIP_R_16BF'):
        print('  ', pat, 'count', src.count(pat), flush=True)
print('DONE', flush=True)
