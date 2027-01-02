#!/usr/bin/env python3
"""fq_stream — streaming fake-quant substitution for checkpoints that do not
fit in memory or on the card (the Glimmer route for C2's MODEL/MOE legs).

Reads a safetensors checkpoint tensor-by-tensor (mmap, peak RAM = largest
single tensor), fake-quantizes the selected weight tensors with the C2 NumPy
codec, and writes a new checkpoint whose tensors are BF16 values that are
exactly FP8-representable — i.e. a fake-quantized checkpoint any BF16 vehicle
(including llama.cpp via the house GGUF convert route) can serve. Per-layer /
per-expert masks produce the single-substitution variants the MODEL legs
grade (substitute layer k only -> serve -> compare).

This is a substitution vehicle, not a serving engine: it makes the previously
blocked legs *runnable*; the fixes-first sequencing for real-model work is a
separate gate and is not this file's business.

Usage:
  python3 fq_stream.py --in model_dir_or_file --out out_dir \
      --fmt e4m3fn --granularity per-row [--layers 3,7] [--name-re '.*'] \
      [--skip-re 'embed|lm_head'] [--dry-run]
Writes out_dir/*.safetensors + manifest.json (per-tensor rel-L2, NaN counts,
scale stats). Supports sharded checkpoints (model.safetensors.index.json).
"""
import argparse, json, os, re, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from codec import CODECS, fake_quant_array

DTYPES = {'BF16': ('BF16', 2), 'F16': ('F16', 2), 'F32': ('F32', 4),
          'F64': ('F64', 8), 'I64': ('I64', 8), 'I32': ('I32', 4)}


def bf16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(f32):
    u = np.ascontiguousarray(f32, dtype=np.float32).view(np.uint32)
    # round-to-nearest-even on the dropped 16 bits
    lsb = (u >> 16) & 1
    u = u + 0x7FFF + lsb
    return (u >> 16).astype(np.uint16)


class STFile:
    def __init__(self, path):
        self.path = path
        self.mm = np.memmap(path, dtype=np.uint8, mode='r')
        (hlen,) = struct.unpack('<Q', self.mm[:8].tobytes())
        self.hlen = hlen
        self.header = json.loads(self.mm[8:8 + hlen].tobytes())
        self.base = 8 + hlen

    def tensor_bytes(self, name):
        info = self.header[name]
        a, b = info['data_offsets']
        return self.mm[self.base + a:self.base + b]

    def tensor_f32(self, name):
        info = self.header[name]
        dt = info['dtype']
        raw = self.tensor_bytes(name)
        shape = info['shape']
        if dt == 'BF16':
            return bf16_to_f32(raw.view(np.uint16).copy()).reshape(shape)
        if dt == 'F16':
            return raw.view(np.float16).copy().astype(np.float32).reshape(shape)
        if dt == 'F32':
            return raw.view(np.float32).copy().reshape(shape)
        raise ValueError(f'{name}: dtype {dt} not a float weight dtype')


def write_st(path, tensors):
    """tensors: {name: (dtype_str, shape, raw_uint8_bytes)}"""
    header = {}
    off = 0
    items = sorted(tensors.items())
    for name, (dt, shape, raw) in items:
        header[name] = {'dtype': dt, 'shape': list(shape),
                        'data_offsets': [off, off + len(raw)]}
        off += len(raw)
    hj = json.dumps(header).encode()
    with open(path, 'wb') as f:
        f.write(struct.pack('<Q', len(hj)))
        f.write(hj)
        for name, (dt, shape, raw) in items:
            f.write(raw)


def layer_nums(name):
    return [int(t) for t in re.findall(r'(?:layers|block|h)\.(\d+)', name)]


def process_file(in_path, out_path, args, codec):
    st = STFile(in_path)
    out_tensors = {}
    manifest = {}
    name_re = re.compile(args.name_re) if args.name_re else None
    skip_re = re.compile(args.skip_re) if args.skip_re else None
    layers = set(int(x) for x in args.layers.split(',')) if args.layers else None
    for name in st.header:
        if name == '__metadata__':
            continue
        info = st.header[name]
        dt, shape = info['dtype'], info['shape']
        target = (dt in ('BF16', 'F16', 'F32') and len(shape) == 2
                  and (name_re is None or name_re.search(name))
                  and not (skip_re and skip_re.search(name))
                  and (layers is None or any(n in layers for n in layer_nums(name))))
        if target and not args.dry_run:
            w = st.tensor_f32(name).astype(np.float64)
            dq, qi = fake_quant_array(w, codec, args.granularity, block=args.block,
                                      scale_round=args.scale_round)
            rel = float(np.sqrt(np.mean((dq - w) ** 2)) / max(np.sqrt(np.mean(w ** 2)), 1e-30))
            manifest[name] = {'rel_l2': rel, 'nan_inputs': qi['nan_inputs'],
                              'granularity': args.granularity, 'fmt': args.fmt}
            out_tensors[name] = ('BF16', shape, f32_to_bf16(dq.astype(np.float32)).tobytes())
        elif target:
            manifest[name] = {'would_quantize': True}
            out_tensors[name] = (dt, shape, st.tensor_bytes(name).tobytes())
        else:
            out_tensors[name] = (dt, shape, st.tensor_bytes(name).tobytes())
    if not args.dry_run:
        write_st(out_path, out_tensors)
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='inp', required=True)
    ap.add_argument('--out', dest='out', required=True)
    ap.add_argument('--fmt', default='e4m3fn', choices=list(CODECS))
    ap.add_argument('--granularity', default='per-row',
                    choices=['per-tensor', 'per-row', 'block'])
    ap.add_argument('--block', type=int, default=32)
    ap.add_argument('--scale-round', default='rne', choices=['rne', 'up', 'down'])
    ap.add_argument('--layers', default=None, help='comma list; only these layers quantized')
    ap.add_argument('--name-re', default=None)
    ap.add_argument('--skip-re', default='embed|lm_head|shared_head')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    codec = CODECS[args.fmt]
    os.makedirs(args.out, exist_ok=True)
    full_manifest = {}
    if os.path.isdir(args.inp):
        idx_path = os.path.join(args.inp, 'model.safetensors.index.json')
        if os.path.exists(idx_path):
            shards = sorted(set(json.load(open(idx_path))['weight_map'].values()))
        else:
            shards = [f for f in sorted(os.listdir(args.inp)) if f.endswith('.safetensors')]
        for shard in shards:
            m = process_file(os.path.join(args.inp, shard),
                             os.path.join(args.out, shard), args, codec)
            full_manifest.update(m)
            print(f'{shard}: {len(m)} tensors quantized', flush=True)
        if os.path.exists(idx_path) and not args.dry_run:
            with open(idx_path) as f:
                idx = f.read()
            with open(os.path.join(args.out, 'model.safetensors.index.json'), 'w') as f:
                f.write(idx)
    else:
        full_manifest = process_file(args.inp, os.path.join(args.out, 'model.safetensors'),
                                     args, codec)
    with open(os.path.join(args.out, 'manifest.json'), 'w') as f:
        json.dump(full_manifest, f, indent=1)
    n_nan = sum(v.get('nan_inputs', 0) for v in full_manifest.values())
    print(f'DONE: {len(full_manifest)} tensors, total NaN inputs seen: {n_nan}')


if __name__ == '__main__':
    main()
