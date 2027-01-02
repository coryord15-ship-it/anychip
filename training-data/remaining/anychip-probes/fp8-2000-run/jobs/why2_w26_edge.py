#!/usr/bin/env python3
"""W26 edge pin: per-candidate times at B = 65, 72, 80 (operand footprint
65/72/80 MiB vs the 64 MB Infinity Cache) — does the shared step sit
exactly at the cache boundary?"""
import os, subprocess, json
BIN = os.path.expanduser('~/why-phase/batchbench')
for B in (65, 72, 80):
    r = subprocess.run([BIN, 'bpick', 'e4m3', 'TN', '128', '128', '4096',
                        str(B), '--want', '12'],
                       capture_output=True, text=True, timeout=2400)
    cands = []
    for ln in r.stdout.splitlines():
        if '"cand"' in ln:
            cands.append(json.loads(ln))
    sel = {c['idx']: round(c['us_per_gemm'], 3) for c in cands
           if c['idx'] in (9573, 9564, 9565, 9582) and c.get('us_per_gemm', -1) > 0}
    pick = cands[0]['idx'] if cands else None
    print(f'B={B} (footprint {B} MiB): pick {pick} | per-candidate us/gemm {sel}', flush=True)
print('DONE', flush=True)
