#!/usr/bin/env python3
"""WHY phase session 2 — W26: batched per-GEMM time non-monotone in B on
128x128x4096 (session-7 #554). Per-candidate timing at each B across the
pick-churn zone: is the hump pick churn (heuristic artefact) or genuine
per-B kernel behaviour?"""
import os, subprocess, json
BIN = os.path.expanduser('~/why-phase/batchbench')
OUT = os.path.expanduser('~/fp8-2000-run-out/why2_w26.json')
recs = []
BS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 34, 48, 64, 89, 100, 128, 200, 500, 2000]
for B in BS:
    r = subprocess.run([BIN, 'bpick', 'e4m3', 'TN', '128', '128', '4096',
                        str(B), '--want', '12'],
                       capture_output=True, text=True, timeout=2400)
    head, cands, ref = None, [], None
    for ln in r.stdout.splitlines():
        if '"list"' in ln:
            head = json.loads(ln)
        elif '"cand"' in ln:
            cands.append(json.loads(ln))
        elif 'pick_refcheck' in ln:
            ref = json.loads(ln)
    if head is None:
        print(f'B={B}: ERROR', r.stdout[-200:], r.stderr[-200:], flush=True)
        continue
    ok = [c for c in cands if c.get('us_per_gemm', -1) > 0]
    pick = ok[0] if ok else None
    best = min(ok, key=lambda c: c['us_per_gemm']) if ok else None
    rec = {'B': B, 'n': head['n'], 'list': head['list'],
           'timed': [[c['cand'], c['idx'], c['us_per_gemm']] for c in ok],
           'ref': ref}
    recs.append(rec)
    print(f"B={B}: pick {pick['idx']} {pick['us_per_gemm']:.3f} us/gemm | "
          f"best {best['idx']} {best['us_per_gemm']:.3f} (rank {best['cand']}) | "
          f"ratio {pick['us_per_gemm']/best['us_per_gemm']:.2f} | "
          f"ref {ref['rel_l2'] if ref else None}", flush=True)
    with open(OUT, 'w') as f:
        json.dump(recs, f, indent=1)
print('WROTE', OUT, flush=True)
print('DONE', flush=True)
