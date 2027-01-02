#!/usr/bin/env python3
"""WHY phase W20 — LD+1 on B costs FP8 +25% (#453-#455): per-candidate timing
at padB=0 vs padB=1 via fp8bench's proven ldpad mode (E4M3 TN 1024^3, the
#452/#453 shape; BF16 arm for the #455 comparison)."""
import os, subprocess, sys
BENCH = os.path.expanduser('~/fp8-hammer/fp8bench')
OUT = os.path.expanduser('~/fp8-2000-run-out/why_w20_ldpad.txt')
os.makedirs(os.path.dirname(OUT), exist_ok=True)
seg = os.path.expanduser('~/fp8-hammer/seg_f8_ldpad.txt')
print('--- proven ldpad cell syntax (seg_f8_ldpad.txt) ---', flush=True)
if os.path.exists(seg):
    print(open(seg).read()[:800], flush=True)
cells = [
    ['ldpad', 'e4m3', 'TN', '1024', '1024', '1024', '--padB', '1', '--top', '16', '--want', '24'],
    ['ldpad', 'bf16', 'TN', '1024', '1024', '1024', '--padB', '1', '--top', '16', '--want', '24'],
]
with open(OUT, 'w') as f:
    for c in cells:
        print('RUN', ' '.join(c), flush=True)
        r = subprocess.run([BENCH] + c, capture_output=True, text=True, timeout=1200)
        f.write('CELL ' + ' '.join(c) + '\n' + r.stdout + '\n' + r.stderr[-500:] + '\n')
        f.flush()
        print(r.stdout[-2500:], flush=True)
        print('rc', r.returncode, flush=True)
print('WROTE', OUT, flush=True)
print('DONE', flush=True)
