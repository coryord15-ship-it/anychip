#!/usr/bin/env python3
"""Recon: list norm-ish tensor names in the session-3 Qwen4 capture bin."""
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
import struct
import numpy as np

OUTD = os.path.expanduser('~/fp8-2000-run-out')

def load_bin(path):
    entries = {}
    with open(path, 'rb') as f:
        n = struct.unpack('<I', f.read(4))[0]
        for _ in range(n):
            nl = struct.unpack('<H', f.read(2))[0]
            name = f.read(nl).decode()
            struct.unpack('<Q Q', f.read(16))
            nr = struct.unpack('<I', f.read(4))[0]
            entries[name] = np.frombuffer(f.read(4 * nr), dtype=np.float32).copy()
    return entries

QW = load_bin(f'{OUTD}/act_qwen4.bin')
import re
SUFFIX = re.compile(r'\s*\((view|permuted|reshaped|transposed)\)\s*$')
def base_of(name):
    n = name
    while SUFFIX.search(n):
        n = SUFFIX.sub('', n)
    m = re.match(r'^(.*)-(\d+)$', n)
    return m.group(1) if m else n
from collections import Counter
cnt = Counter(base_of(k) for k in QW)
print(f'total={len(QW)}', flush=True)
for b, c in sorted(cnt.items()):
    if 'norm' in b or b in ('norm', 'result_norm'):
        print(f'BASE {b}: {c} tensors', flush=True)
print('ALL_BASES_COUNT:', len(cnt), flush=True)
print('RECON_DONE', flush=True)
