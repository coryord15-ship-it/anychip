#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""MODEL family: per-tensor FP8 census of Glimmer 1.5 HF weights (Linux side).
Chunked accumulation - never materialises a full float64 tensor (the first
version died on the 1.34B-element embedding)."""
import json, os, struct
import numpy as np
MODEL = '/mnt/nvme-stage/models/glimmer-1.5-hf'
OUT = os.path.expanduser('~/fp8-2000-run-out/model_census.jsonl')
done = set()
if os.path.exists(OUT):
    for line in open(OUT):
        try: done.add(json.loads(line)['name'])
        except Exception: pass
idx = json.load(open(os.path.join(MODEL, 'model.safetensors.index.json')))
shards = {}
for name, shard in idx['weight_map'].items():
    shards.setdefault(shard, []).append(name)
print(f'tensors {len(idx["weight_map"])} shards {len(shards)} already {len(done)}', flush=True)
VALS = []
for e in range(8):
    for m in range(8):
        VALS.append(m * 0.001953125 if e == 0 else (1 + m / 8.0) * 2.0 ** (e - 7))
VALS = np.array(sorted(set(VALS)), dtype=np.float64)
V5 = []
for e in range(16):
    for m in range(4):
        V5.append(m * 0.25 * 2.0 ** -14 if e == 0 else (1 + m / 4.0) * 2.0 ** (e - 15))
V5 = np.array(sorted(set(V5)), dtype=np.float64)
def dq_of(mag, table):
    i = np.clip(np.searchsorted(table, mag, side='left'), 1, len(table) - 1)
    lo, hi = table[i - 1], table[i]
    return np.where(mag - lo <= hi - mag, lo, hi)
def census(x):
    flat = x.reshape(-1)
    amax = float(np.abs(flat).max())
    samp = flat[::max(1, flat.size // 2_000_000)]
    p999 = float(np.quantile(np.abs(samp), 0.999))
    out = {}
    for tag, table, maxf in (('e4m3', VALS, 448.0), ('e5m2', V5, 57344.0)):
        s = amax / maxf if amax > 0 else 1.0
        se = sx = 0.0
        for i in range(0, flat.size, 4_000_000):
            c = flat[i:i + 4_000_000].astype(np.float64)
            dq = dq_of(np.abs(c) / s, table) * s * np.sign(c)
            se += float(((dq - c) ** 2).sum()); sx += float((c ** 2).sum())
        out[tag] = float(np.sqrt(se / max(sx, 1e-300)))
    return out, amax, p999
def read_tensor(shard, name):
    with open(os.path.join(MODEL, shard), 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        hdr = json.loads(f.read(n))
        info = hdr[name]
        dt = info['dtype']; shape = info['shape']
        off = 8 + n + info['data_offsets'][0]; ln = info['data_offsets'][1] - info['data_offsets'][0]
        f.seek(off); raw = f.read(ln)
    if dt == 'BF16':
        a = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
        return (a << 16).view(np.float32).reshape(shape)
    if dt == 'F16': return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
    if dt == 'F32': return np.frombuffer(raw, dtype=np.float32).reshape(shape)
    raise ValueError(dt)
n_done = 0
with open(OUT, 'a') as ck:
    for shard in sorted(shards):
        for name in shards[shard]:
            if name in done or not name.endswith('weight'): continue
            x = read_tensor(shard, name)
            errs, amax, p999 = census(x)
            row_err = None
            if x.ndim == 2 and x.shape[0] <= 8192:
                es = []
                for r in range(0, x.shape[0], max(1, x.shape[0] // 64)):
                    e1, _, _ = census(x[r:r + 1].reshape(-1).astype(np.float32))
                    es.append(e1['e4m3'])
                row_err = float(np.mean(es))
            rec = {'name': name, 'shape': list(x.shape), 'numel': int(x.size),
                   'e4m3': errs['e4m3'], 'e5m2': errs['e5m2'],
                   'amax_over_p999': float(amax / max(p999, 1e-300)),
                   'row_e4m3_sample': row_err}
            ck.write(json.dumps(rec) + '\n'); ck.flush()
            n_done += 1
            if n_done % 10 == 0: print(f'progress {n_done}', flush=True)
print(f'CENSUS DONE new={n_done}', flush=True)
