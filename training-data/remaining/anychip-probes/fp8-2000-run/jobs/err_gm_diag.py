#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
import glob, json, struct, traceback
import numpy as np
GLIMMER_DIR = '/mnt/nvme-stage/models/glimmer-1.5-hf'
def read_safetensors(path):
    with open(path, 'rb') as f:
        hlen = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(hlen)); base = 8 + hlen
        for name, meta in header.items():
            if name == '__metadata__': continue
            b0, b1 = meta['data_offsets']; f.seek(base + b0); raw = f.read(b1 - b0)
            dt = meta['dtype']
            if dt == 'BF16':
                u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32); arr = (u << 16).view(np.float32)
            elif dt == 'F16': arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
            elif dt == 'F32': arr = np.frombuffer(raw, dtype=np.float32)
            else: raise ValueError(dt)
            yield name, np.ascontiguousarray(arr, dtype=np.float32), tuple(meta['shape'])
try:
    shards = sorted(glob.glob(os.path.join(GLIMMER_DIR, '*.safetensors')))
    print('shards:', len(shards), flush=True)
    names = []
    for sp in shards[:1]:
        with open(sp, 'rb') as f:
            hlen = struct.unpack('<Q', f.read(8))[0]; header = json.loads(f.read(hlen))
        names = [n for n in header if 'layers.10.' in n][:12]
    print('layer10 names sample:', names, flush=True)
    for sp in shards:
        with open(sp, 'rb') as f:
            hlen = struct.unpack('<Q', f.read(8))[0]; header = json.loads(f.read(hlen))
        for name in header:
            if 'q_proj' in name and 'layers.10.' in name:
                print('found', name, 'in', os.path.basename(sp), flush=True)
                for n2, arr, shape in read_safetensors(sp):
                    if n2 == name:
                        print('loaded', n2, shape, arr.dtype, flush=True)
                        sys.exit(0)
    print('NOT FOUND', flush=True)
except Exception:
    traceback.print_exc()
