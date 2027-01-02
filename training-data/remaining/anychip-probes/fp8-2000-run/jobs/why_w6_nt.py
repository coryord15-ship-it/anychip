#!/usr/bin/env python3
"""WHY phase W6 — NT-lane check (the Hammer F3 lane) at the valley coordinates."""
import os, subprocess
BENCH = os.path.expanduser('~/fp8-hammer/fp8bench')
for (m, n, k) in [(256, 256, 2048), (512, 512, 4096), (512, 512, 5120), (128, 128, 2048)]:
    row = {}
    for fmt in ['e4m3', 'bf16']:
        r = subprocess.run([BENCH, 'pick', fmt, 'NT', str(m), str(n), str(k), '--top', '8'],
                           capture_output=True, text=True, timeout=900)
        js = [ln for ln in r.stdout.splitlines() if ln.startswith('{"mode":"pick"')]
        if js:
            import json
            d = json.loads(js[0])
            row[fmt] = (d['pick_index'], d['pick_ms'], d['best_ms'])
    if len(row) == 2:
        print(f"{m}x{n}x{k} NT: e4m3 pick {row['e4m3'][1]:.4f} ms (best {row['e4m3'][2]:.4f}) | "
              f"bf16 pick {row['bf16'][1]:.4f} ms (best {row['bf16'][2]:.4f}) | "
              f"pick ratio bf16/e4m3 {row['bf16'][1]/row['e4m3'][1]:.2f}x | "
              f"best ratio {row['bf16'][2]/row['e4m3'][2]:.2f}x", flush=True)
    else:
        print(m, n, k, 'INCOMPLETE', row, flush=True)
print('DONE', flush=True)
