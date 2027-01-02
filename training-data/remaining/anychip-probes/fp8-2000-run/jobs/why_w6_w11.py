#!/usr/bin/env python3
"""WHY phase W11 + W6 — candidate-level timing, FP8 vs BF16.
W11: fixed 128x128 TN, K ladder — does FP8's growing lead come from its own
picks improving or BF16's degrading with K?
W6: the mid-K valley shapes vs controls — is the valley in the pick or in
the best available kernel?"""
import os, subprocess, json
BIN = os.path.expanduser('~/why-phase/whybench')
OUT = os.path.expanduser('~/fp8-2000-run-out/why_w6_w11.json')
results = []

def cands(fmt, m, n, k):
    args = [BIN, 'cands', fmt, 'TN', str(m), str(n), str(k), '--want', '24']
    r = subprocess.run(args, capture_output=True, text=True, timeout=1200)
    cs = []
    for ln in r.stdout.splitlines():
        if '"cand"' in ln:
            cs.append(json.loads(ln))
    ok = [c for c in cs if c['ms'] > 0]
    if not ok:
        return {'fmt': fmt, 'M': m, 'N': n, 'K': k, 'error': 'no timed candidates'}
    pick = ok[0]
    best = min(ok, key=lambda c: c['ms'])
    rec = {'fmt': fmt, 'M': m, 'N': n, 'K': k, 'pick_idx': pick['idx'],
           'pick_ms': pick['ms'], 'best_idx': best['idx'], 'best_ms': best['ms'],
           'best_rank': best['cand'], 'ratio': round(pick['ms'] / best['ms'], 3)}
    results.append(rec)
    with open(OUT, 'w') as f:
        json.dump(results, f, indent=1)
    print(f"{fmt} {m}x{n}x{k}: pick {pick['idx']} {pick['ms']:.4f} ms | "
          f"best {best['idx']} {best['ms']:.4f} ms (rank {best['cand']}) | pick/best {rec['ratio']}", flush=True)
    return rec

print('--- W11: K ladder at 128x128 TN ---', flush=True)
ladder = {}
for k in [1024, 4096, 16384, 65536, 262144, 524288]:
    a = cands('e4m3', 128, 128, k)
    b = cands('bf16', 128, 128, k)
    if 'pick_ms' in a and 'pick_ms' in b:
        print(f"  K={k}: pick lead bf16/e4m3 = {b['pick_ms']/a['pick_ms']:.2f}x | "
              f"best lead = {b['best_ms']/a['best_ms']:.2f}x", flush=True)

print('--- W6: valley shapes + controls ---', flush=True)
for (m, n, k) in [(256, 256, 1024), (256, 256, 2048), (256, 256, 4096),
                  (512, 512, 2048), (512, 512, 4096), (512, 512, 5120),
                  (1024, 1024, 2048)]:
    a = cands('e4m3', m, n, k)
    b = cands('bf16', m, n, k)
    if 'pick_ms' in a and 'pick_ms' in b:
        print(f"  {m}x{n}x{k}: pick ratio bf16/e4m3 = {b['pick_ms']/a['pick_ms']:.2f}x | "
              f"best ratio = {b['best_ms']/a['best_ms']:.2f}x", flush=True)

print('WROTE', OUT, flush=True)
print('DONE', flush=True)
