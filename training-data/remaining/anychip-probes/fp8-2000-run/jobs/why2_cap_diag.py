import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""Diagnose the mixed class's saturated pooled error: where does the
pool's energy live? Per-entry max/rms for mixed vs prose/special."""
import json, math, struct, time
import numpy as np
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
D = os.path.expanduser('~/fp8-2000-run-out')

def load_bin(path):
    entries = {}
    with open(path, 'rb') as f:
        n = struct.unpack('<I', f.read(4))[0]
        for _ in range(n):
            nl = struct.unpack('<H', f.read(2))[0]
            name = f.read(nl).decode()
            total, seen = struct.unpack('<Q Q', f.read(16))
            nr = struct.unpack('<I', f.read(4))[0]
            arr = np.frombuffer(f.read(4*nr), dtype=np.float32).copy()
            entries[name] = arr
    return entries

for cls, fn in (('prose', 'act2_qwen4.bin'), ('mixed', 'cap9_qwen4_mixed.bin'), ('special', 'cap9_qwen4_special.bin')):
    ent = load_bin(f'{D}/{fn}')
    # per-entry energy concentration
    rows = []
    tot_e = 0.0
    for k, a in ent.items():
        if a.size:
            e = float((a.astype(np.float64)**2).sum()); tot_e += e
            rows.append((e, k, float(np.abs(a).max()), a.size))
    rows.sort(reverse=True)
    top = rows[:5]
    allv = np.concatenate([a for a in ent.values() if a.size])
    rng = np.random.default_rng(7)
    if allv.size > 2_000_000: allv = allv[rng.choice(allv.size, 2_000_000, replace=False)]
    av = np.abs(allv.astype(np.float64))
    order = np.sort(av)[::-1]
    cum = np.cumsum(order**2) / float((order**2).sum())
    hb(f'{cls}: pool max {order[0]:.4g} p999.9 {np.quantile(av, 0.9999):.4g} | top1 entry energy share {top[0][0]/tot_e:.3f} | '
       f'top10 values energy share {cum[9]:.3f} top100 {cum[99]:.3f} top1000 {cum[999]:.3f}')
    for e, k, mx, sz in top:
        hb(f'   top entry {k[:70]} energy share {e/tot_e:.3f} max {mx:.4g} n {sz}')
    del ent, allv
print('DONE')
