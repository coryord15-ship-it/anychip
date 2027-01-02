#!/usr/bin/env python3
"""WHY phase W6 — re-run the valley coordinates on the Hammer's OWN bench
(fp8bench pick mode), NN and TN orientations, to check whether the 0.80x
valley is an orientation/instrument artefact."""
import os, subprocess
BENCH = os.path.expanduser('~/fp8-hammer/fp8bench')
cells = []
for lay in ['NN', 'TN']:
    for (m, n, k) in [(256, 256, 2048), (512, 512, 4096), (512, 512, 5120)]:
        for fmt in ['e4m3', 'bf16']:
            cells.append(['pick', fmt, lay, str(m), str(n), str(k), '--top', '8'])
for c in cells:
    r = subprocess.run([BENCH] + c, capture_output=True, text=True, timeout=900)
    js = [ln for ln in r.stdout.splitlines() if ln.startswith('{"mode":"pick"')]
    print(' '.join(c[1:]), '->', js[0][:300] if js else ('NO JSON rc=%d %s' % (r.returncode, r.stderr[-200:])), flush=True)
print('DONE', flush=True)
