import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""WHY W10: prime-dimension pick degradation factored against tail
arithmetic. whybench cands at square shapes crossing tile boundaries:
pow2, pow2+remainder, prime. FP8 TN + BF16 TN."""
import subprocess, json, time
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
WB = os.path.expanduser('~/why-phase/whybench')
OUT = os.path.expanduser('~/fp8-2000-run-out')
SHAPES = [(2048, 2048), (2176, 2176), (2111, 2111), (2304, 2304), (4096, 4096), (4099, 4099), (4224, 4224)]
res = {}
for (M, N) in SHAPES:
    for dt in ('e4m3', 'bf16'):
        tag = f'{dt}_{M}x{N}'
        r = subprocess.run([WB, 'cands', dt, 'TN', str(M), str(N), '4096', '24'], capture_output=True, text=True)
        rows = []
        for line in r.stdout.splitlines():
            line = line.strip()
            if line.startswith('{"cand"'):
                d = json.loads(line)
                rows.append({'idx': d['idx'], 'ms': d['ms'], 'rank': d['cand']})
        rows.sort(key=lambda x: x['rank'])
        if rows:
            pick = rows[0]; best = min(rows, key=lambda x: x['ms'])
            res[tag] = {'ncands': len(rows), 'pick_idx': pick['idx'], 'pick_ms': pick['ms'],
                        'best_ms': best['ms'], 'ratio': round(pick['ms'] / best['ms'], 3), 'best8_ms': min(x['ms'] for x in rows[:8]),
                        'M_mod128': M % 128, 'N_mod128': N % 128,
                        'pad_frac': round(((128 - M % 128) % 128) / M + ((128 - N % 128) % 128) / N, 4)}
            hb(f'{tag}: ratio {res[tag]["ratio"]} pick {pick["idx"]} pad_frac {res[tag]["pad_frac"]}')
        else:
            res[tag] = {'error': r.stdout[-200:] + r.stderr[-200:]}
            hb(f'{tag}: NO ROWS')
with open(f'{OUT}/why2_w10.json', 'w') as fh: json.dump(res, fh, indent=1)
hb('WROTE why2_w10.json')
print('DONE')
