#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 5 recon19: the cap_qwen4_norm24 fullsave name 'ffn_norm-24'
never fired. Extract the exact graph tensor names from the capture stats text
(regex over raw text - the file contains NaN literals strict JSON rejects):
all names containing 'norm' at layer 24, plus every distinct name pattern with
the layer suffix stripped, counted."""
import re
txt = open(os.path.expanduser('~/fp8-2000-run-out/actq_norm24.stats.json')).read()
pairs = re.findall(r'"([^"]+)":\s*\{"type":"[^"]+", "ne":\[([^\]]+)\]', txt)
print('entries parsed:', len(pairs), flush=True)
print('--- names containing norm AND 24 ---', flush=True)
for nm, ne in pairs:
    if 'norm' in nm and '24' in nm:
        print(nm, 'ne', ne, flush=True)
print('--- name patterns (layer suffix stripped), counts ---', flush=True)
from collections import Counter
c = Counter(re.sub(r'-\d+$', '-N', nm) for nm, _ in pairs)
for pat, n in sorted(c.items()):
    if 'norm' in pat or 'ffn' in pat:
        print(pat, n, flush=True)
print('RECON19 DONE', flush=True)
