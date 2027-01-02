#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
import glob, json, struct, traceback
import numpy as np
import torch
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
def load_t(want_sub, want_layer=None):
    for sp in sorted(glob.glob(os.path.join(GLIMMER_DIR, '*.safetensors'))):
        with open(sp, 'rb') as f:
            hlen = struct.unpack('<Q', f.read(8))[0]; header = json.loads(f.read(hlen))
        for name in header:
            if want_sub in name and (want_layer is None or f'layers.{want_layer}.' in name):
                for n2, arr, shape in read_safetensors(sp):
                    if n2 == name: return name, arr.reshape(shape), shape
    raise KeyError(want_sub)
try:
    # how many layers exist?
    import re
    layers = set()
    for sp in sorted(glob.glob(os.path.join(GLIMMER_DIR, '*.safetensors'))):
        with open(sp, 'rb') as f:
            hlen = struct.unpack('<Q', f.read(8))[0]; header = json.loads(f.read(hlen))
        for name in header:
            m = re.search(r'layers\.(\d+)\.', name)
            if m: layers.add(int(m.group(1)))
    print('layers present:', sorted(layers), flush=True)
    for layer in (2, 6, 10, 14, 18, 22, 26, 30):
        try:
            name, arr, shape = load_t('down_proj', layer)
            print(f'layer {layer}: {shape} ok, rss-free', flush=True)
            del arr
        except Exception as ex:
            print(f'layer {layer}: {type(ex).__name__} {str(ex)[:80]}', flush=True)
except Exception:
    traceback.print_exc()
