import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
import struct
import numpy as np
def sizes(path):
    out = []
    with open(path, 'rb') as f:
        n = struct.unpack('<I', f.read(4))[0]
        for _ in range(n):
            nl = struct.unpack('<H', f.read(2))[0]
            name = f.read(nl).decode()
            total, seen = struct.unpack('<Q Q', f.read(16))
            nr = struct.unpack('<I', f.read(4))[0]
            f.seek(4 * nr, 1)
            out.append((name, nr, total))
    return out
for fn in ('act2_qwen4.bin', 'act_glimmer_base.bin'):
    S = sizes(os.path.expanduser(f'~/fp8-2000-run-out/{fn}'))
    arr = np.array([s[1] for s in S])
    print(fn, 'entries', len(S), 'reservoir sizes: min', arr.min(), 'median', int(np.median(arr)), 'max', arr.max(), flush=True)
    print(' sample:', S[:3], flush=True)
import json
SER = json.load(open(os.path.expanduser('~/fp8-2000-run-out/act2_qwen4.series.json')))
print('series entries:', len(SER), 'sample lens:', [len(v) for v in list(SER.values())[:5]], 'keys sample:', list(SER)[:3], flush=True)
