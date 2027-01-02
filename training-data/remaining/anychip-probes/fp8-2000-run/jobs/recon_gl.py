import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
import struct
def keys(path, limit=8):
    out = []
    with open(path, 'rb') as f:
        n = struct.unpack('<I', f.read(4))[0]
        print('entries:', n, flush=True)
        for _ in range(n):
            nl = struct.unpack('<H', f.read(2))[0]
            name = f.read(nl).decode()
            total, seen = struct.unpack('<Q Q', f.read(16))
            nr = struct.unpack('<I', f.read(4))[0]
            f.seek(4 * nr, 1)
            if 'ffn_up-24' in name or 'ffn_up-8' in name or len(out) < 3: out.append((name, nr))
    return out
for name, nr in keys(os.path.expanduser('~/fp8-2000-run-out/act_glimmer.bin'))[:10]:
    print(name, nr, flush=True)
