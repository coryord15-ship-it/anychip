#!/usr/bin/env python3
import os, sys, struct
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
import numpy as np
p = os.path.expanduser('~/fp8-2000-run-out/cap9_qwen4_math.stream.bin')
data = open(p, 'rb').read()
print('file bytes', len(data), flush=True)
off = 0; seen = {}; nrec = 0
while off < len(data):
    nl = struct.unpack_from('<H', data, off)[0]; off += 2
    name = data[off:off+nl].decode(); off += nl
    ne0, ne1, total = struct.unpack_from('<III', data, off); off += 12
    key = (name, ne0, ne1, total)
    if key not in seen:
        arr = np.frombuffer(data[off:off+4*min(total, 4096)], dtype=np.float32)
        seen[key] = 1
        print(f'{name} ne=[{ne0},{ne1}] total={total} head min {arr.min():.4f} max {arr.max():.4f}', flush=True)
    off += 4*total; nrec += 1
print('records', nrec, 'distinct', len(seen), flush=True)
print('DONE', flush=True)
