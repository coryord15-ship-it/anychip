import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""WHY W22: per-call picks for the #485/#486 split shapes vs the
whole shape (e4m3 TN, K=4096): whole 2048x2048, split-N halves
2048x1024, split-M halves 1024x2048. Pick and best per shape."""
import subprocess, json, time
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
WB = os.path.expanduser('~/why-phase/whybench')
OUT = os.path.expanduser('~/fp8-2000-run-out')
res = {}
for (M, N, tag) in [(2048, 2048, 'whole'), (2048, 1024, 'splitN_half'), (1024, 2048, 'splitM_half')]:
    r = subprocess.run([WB, 'cands', 'e4m3', 'TN', str(M), str(N), '4096', '24'], capture_output=True, text=True)
    rows = []
    for line in r.stdout.splitlines():
        line = line.strip()
        if line.startswith('{"cand"'):
            d = json.loads(line)
            rows.append({'idx': d['idx'], 'ms': d['ms'], 'rank': d['cand']})
    rows.sort(key=lambda x: x['rank'])
    pick = rows[0]; best = min(rows, key=lambda x: x['ms'])
    res[tag] = {'shape': f'{M}x{N}x4096', 'ncands': len(rows), 'pick_idx': pick['idx'], 'pick_ms': pick['ms'],
                'best_idx': best['idx'], 'best_ms': best['ms'], 'ratio': round(pick['ms'] / best['ms'], 3)}
    hb(f"{tag}: pick {pick['idx']} {pick['ms']:.4f} ms | best {best['idx']} {best['ms']:.4f} | ratio {res[tag]['ratio']}")
with open(f'{OUT}/why2_w22.json', 'w') as fh: json.dump(res, fh, indent=1)
hb('WROTE why2_w22.json')
print('DONE')
