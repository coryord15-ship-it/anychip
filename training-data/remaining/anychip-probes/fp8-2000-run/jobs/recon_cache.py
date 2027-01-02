import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
import struct
def keys(path):
    out = []
    with open(path, 'rb') as f:
        n = struct.unpack('<I', f.read(4))[0]
        for _ in range(n):
            nl = struct.unpack('<H', f.read(2))[0]
            name = f.read(nl).decode()
            total, seen = struct.unpack('<Q Q', f.read(16))
            nr = struct.unpack('<I', f.read(4))[0]
            f.seek(4 * nr, 1)
            out.append((name, nr))
    return out
K = keys(os.path.expanduser('~/fp8-2000-run-out/act2_qwen4.bin'))
cache = [k for k in K if 'cache' in k[0]]
print('cache entries:', len(cache), 'sample:', cache[:4], flush=True)
wk = [k for k in K if '|W' in k[0]]
print('window entries:', len(wk), 'sample:', wk[:4], flush=True)
phases = {}
for name, _ in K:
    p = name.split('|')[-1] if '|' in name else '?'
    phases[p] = phases.get(p, 0) + 1
print('phases:', phases, flush=True)
