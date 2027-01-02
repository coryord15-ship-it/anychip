#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 5 recon18: (a) GGUF header dump of blk.24.* tensors of the
Qwen4 F16 GGUF (router weight existence + dims); (b) exact tensor names/shapes
containing '-24' or 'norm' from the session-3 Qwen4 capture stats, so the
lab4c full-save can target the real layer-24 pre-FFN norm tensor name."""
import json, struct

F16 = '/mnt/nvme-stage/models/work/auth-phase2/qwen4-f16.gguf'

def rd_str(f):
    n = struct.unpack('<Q', f.read(8))[0]
    return f.read(n).decode('utf-8', 'replace')

def skip_val(f, vt):
    if vt == 8:
        rd_str(f)
    elif vt == 9:
        et = struct.unpack('<I', f.read(4))[0]
        n = struct.unpack('<Q', f.read(8))[0]
        for _ in range(n):
            skip_val(f, et)
    else:
        sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}[vt]
        f.read(sz)

with open(F16, 'rb') as f:
    magic = f.read(4)
    ver, = struct.unpack('<I', f.read(4))
    n_tensors, n_kv = struct.unpack('<QQ', f.read(16))
    print('magic', magic, 'ver', ver, 'n_tensors', n_tensors, 'n_kv', n_kv, flush=True)
    for _ in range(n_kv):
        k = rd_str(f)
        vt, = struct.unpack('<I', f.read(4))
        skip_val(f, vt)
    hits = []
    for _ in range(n_tensors):
        name = rd_str(f)
        nd, = struct.unpack('<I', f.read(4))
        dims = struct.unpack('<' + 'Q' * nd, f.read(8 * nd))
        tt, = struct.unpack('<I', f.read(4))
        off, = struct.unpack('<Q', f.read(8))
        if name.startswith('blk.24.') or 'gate_inp' in name and name.startswith('blk.2'):
            hits.append((name, dims, tt))
    print('--- blk.24 / router tensors ---', flush=True)
    for name, dims, tt in hits:
        print(name, 'dims', dims, 'ggml_type', tt, flush=True)

st = os.path.expanduser('~/fp8-2000-run-out/act_qwen4.stats.json')
S = json.load(open(st))
print('--- capture stats: names containing norm (first 12) ---', flush=True)
for nm in [k for k in S if 'norm' in k][:12]:
    print(nm, S[nm]['ne'], S[nm]['type'], flush=True)
print('--- capture stats: names ending -24 ---', flush=True)
for nm in [k for k in S if k.endswith('-24')]:
    print(nm, S[nm]['ne'], S[nm]['type'], flush=True)
print('RECON18 DONE', flush=True)
