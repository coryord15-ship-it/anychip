#!/usr/bin/env python3
"""WHY phase W3 — workspace pick flips (wave-2 #37): pick-vs-workspace curves
for the FP16 34.4x shape and the FP32 TN K=16384 flip family, plus an FP8
immunity control and a BF16 cross-check. Tests the eligibility model:
pick(ws) = top-ranked candidate whose workspaceSize <= ws."""
import os, subprocess
BIN = os.path.expanduser('~/why-phase/whybench')
OUT = os.path.expanduser('~/fp8-2000-run-out/why_w3_wscurve.txt')
os.makedirs(os.path.dirname(OUT), exist_ok=True)
shapes = [
    ('fp16', 'TN', 16, 2, 1048576),
]
for s in [1, 2, 4, 8, 16, 32, 64, 100, 128, 256, 512]:
    shapes.append(('fp32', 'TN', s, s, 16384))
shapes.append(('fp32', 'TN', 1, 4096, 16384))
shapes.append(('e4m3', 'TN', 128, 128, 16384))   # FP8 immunity control
shapes.append(('bf16', 'TN', 128, 128, 16384))   # BF16 cross-check
with open(OUT, 'w') as f:
    for (fmt, lay, m, n, k) in shapes:
        args = [BIN, 'wscurve', fmt, lay, str(m), str(n), str(k)]
        print('RUN', ' '.join(args[1:]), flush=True)
        r = subprocess.run(args, capture_output=True, text=True, timeout=1800)
        lines = [ln for ln in r.stdout.splitlines() if ln.startswith('{')]
        f.write('SHAPE ' + ' '.join(args[1:]) + '\n' + '\n'.join(lines) + '\n')
        f.flush()
        for ln in lines:
            print(ln[:600], flush=True)
        if r.returncode != 0:
            print('rc', r.returncode, r.stderr[-300:], flush=True)
print('WROTE', OUT, flush=True)
print('DONE', flush=True)
