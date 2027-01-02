#!/usr/bin/env python3
"""Recon: list attention tensor names/dims/types in the Qwen4 F16 GGUF."""
import struct

PATH = '/mnt/nvme-stage/models/work/auth-phase2/qwen4-f16.gguf'

def rd_str(f):
    ln = struct.unpack('<Q', f.read(8))[0]
    return f.read(ln).decode('utf-8', 'replace')

def rd_val(f, t):
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if t == 8: return rd_str(f)
    if t == 9:
        et, ln = struct.unpack('<I Q', f.read(12))
        return [rd_val(f, et) for _ in range(ln)]
    raw = f.read(sizes[t])
    fmtch = {0: '<B', 1: '<b', 2: '<h', 3: '<H', 4: '<i', 5: '<I', 6: '<f', 7: '<?', 10: '<q', 11: '<Q', 12: '<d'}
    return struct.unpack(fmtch[t], raw)[0] if t in fmtch else raw

with open(PATH, 'rb') as f:
    magic, version, nt, nkv = struct.unpack('<I I Q Q', f.read(24))
    assert magic == 0x46554747
    for _ in range(nkv):
        k = rd_str(f); t = struct.unpack('<I', f.read(4))[0]
        rd_val(f, t)
    print(f'n_tensors={nt}', flush=True)
    for _ in range(nt):
        name = rd_str(f)
        nd = struct.unpack('<I', f.read(4))[0]
        dims = struct.unpack('<' + 'Q' * nd, f.read(8 * nd))
        tt = struct.unpack('<I', f.read(4))[0]
        f.read(8)
        if name.startswith(('blk.3.', 'blk.7.', 'blk.10.', 'blk.11.')) and 'attn' in name:
            print(f'{name} dims={dims} tt={tt}', flush=True)
print('RECON_DONE', flush=True)
