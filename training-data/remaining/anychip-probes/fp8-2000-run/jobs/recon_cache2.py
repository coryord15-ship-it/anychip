import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
import struct, re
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
import collections
kinds = collections.Counter()
for name, nr in cache:
    b = name.split('|')[0]
    b = re.sub(r'\s*\((view|permuted|reshaped|transposed|copy of.*?)\)\s*', '', b)
    kinds[b.split('-')[0].rsplit('_', 1)[0] if '-' in b else b] += 1
print('cache name stems:', kinds.most_common(8), flush=True)
clean = [k for k in cache if re.match(r'^cache_[a-z]+-\d+\|', k[0]) or re.match(r'^cache_[a-z]+_l\d+\|', k[0])]
print('clean-named:', len(clean), 'sample:', clean[:3], flush=True)
wclean = [k for k in clean if '|W' in k[0]]
print('clean window entries:', len(wclean), 'sample:', wclean[:3], flush=True)
