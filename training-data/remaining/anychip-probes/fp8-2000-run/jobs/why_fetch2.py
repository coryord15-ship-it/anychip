#!/usr/bin/env python3
import os, re
p = os.path.expanduser('~/fp8-2000-run-out/why_w20_ldpad.txt')
txt = open(p).read()
for m in re.finditer(r'\{"mode":"ldpad".*?\}\n', txt, re.S):
    print(m.group(0)[:2400], flush=True)
print('DONE', flush=True)
