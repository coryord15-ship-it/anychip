#!/usr/bin/env python3
"""WHY phase session 2 — W7: the FP8 TT pick species (Hammer F1).
Worst TT cells vs the same shapes in TN/NT/NN: is the TT disease in the
candidate list, the ranking, or the kernels? Plus operand-swapped TN
equivalents of the M=1 TT cells."""
import os, subprocess, json
BIN = os.path.expanduser('~/why-phase/whybench')
OUT = os.path.expanduser('~/fp8-2000-run-out/why2_w7.json')
results = []
if os.path.exists(OUT):
    try:
        results = json.load(open(OUT))
    except Exception:
        results = []
done = {(r['fmt'], r['lay'], r['M'], r['N'], r['K']) for r in results if 'pick_idx' in r}

def cands(fmt, lay, m, n, k):
    key = (fmt, lay, m, n, k)
    if key in done:
        print('SKIP (checkpoint)', key, flush=True)
        return
    args = [BIN, 'cands', fmt, lay, str(m), str(n), str(k), '--want', '24']
    r = subprocess.run(args, capture_output=True, text=True, timeout=1500)
    head, cs = None, []
    for ln in r.stdout.splitlines():
        if '"list"' in ln:
            head = json.loads(ln)
        elif '"cand"' in ln:
            cs.append(json.loads(ln))
    if head is None:
        rec = {'fmt': fmt, 'lay': lay, 'M': m, 'N': n, 'K': k,
               'error': (r.stdout[-300:] + r.stderr[-300:])}
        results.append(rec)
        print('ERR', key, rec['error'][:200], flush=True)
    else:
        ok = [c for c in cs if c.get('ms', -1) > 0]
        rec = {'fmt': fmt, 'lay': lay, 'M': m, 'N': n, 'K': k,
               'n_returned': head['n'], 'list': head['list']}
        if ok:
            pick = ok[0]
            best = min(ok, key=lambda c: c['ms'])
            rec.update({'pick_idx': pick['idx'], 'pick_ms': pick['ms'],
                        'best_idx': best['idx'], 'best_ms': best['ms'],
                        'best_rank': best['cand'],
                        'ratio': round(pick['ms'] / best['ms'], 3),
                        'timed': [[c['cand'], c['idx'], c['ms']] for c in ok]})
            print(f"{fmt} {lay} {m}x{n}x{k}: n={head['n']} pick {pick['idx']} "
                  f"{pick['ms']:.4f} ms | best {best['idx']} {best['ms']:.4f} ms "
                  f"(rank {best['cand']}) | ratio {rec['ratio']}", flush=True)
        else:
            rec['error'] = 'no timed candidates'
            print('NOTIMED', key, flush=True)
        results.append(rec)
    with open(OUT, 'w') as f:
        json.dump(results, f, indent=1)

CELLS = [('e5m2', 1, 6656, 4096), ('e5m2', 1, 4096, 6656),
         ('e5m2', 1, 256, 6656), ('e4m3', 1, 256, 6656),
         ('e4m3', 1, 6656, 4096), ('e4m3', 512, 4096, 6656)]
for fmt, m, n, k in CELLS:
    for lay in ('TT', 'TN', 'NT', 'NN'):
        cands(fmt, lay, m, n, k)
print('--- operand-swapped TN equivalents of the M=1 cells ---', flush=True)
for fmt, m, n, k in CELLS:
    if m == 1:
        cands(fmt, 'TN', n, m, k)
        cands(fmt, 'NT', n, m, k)
print('WROTE', OUT, flush=True)
print('DONE', flush=True)
