#!/usr/bin/env python3
import os, json
p = os.path.expanduser('~/fp8-2000-run-out/why2_w26.json')
recs = json.load(open(p))
def curve(idx):
    out = []
    for r in recs:
        t = next((c for c in r['timed'] if c[1] == idx), None)
        out.append((r['B'], round(t[2], 3) if t else None))
    return out
for idx in (9573, 9564, 9583, 9588, 9565, 9582):
    print(f'idx {idx} per-GEMM us by B:', curve(idx), flush=True)
print('DONE', flush=True)
