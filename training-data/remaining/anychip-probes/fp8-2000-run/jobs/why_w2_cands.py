#!/usr/bin/env python3
"""WHY phase W2 — wave-2 #34: the 17.1x worst pick, FP16 NN 4x4x65536.
Full heuristic candidate set (want=256) with per-candidate times: is the
fast family inside the returned set at all, and where does the pick sit
in the timed order?"""
import os, subprocess, json
BIN = os.path.expanduser('~/why-phase/whybench')
OUT = os.path.expanduser('~/fp8-2000-run-out/why_w2_cands.txt')
args = [BIN, 'cands', 'fp16', 'NN', '4', '4', '65536', '--want', '256']
print('RUN', ' '.join(args[1:]), flush=True)
r = subprocess.run(args, capture_output=True, text=True, timeout=1800)
with open(OUT, 'w') as f:
    f.write(r.stdout)
lines = [ln for ln in r.stdout.splitlines() if ln.startswith('{')]
hdr = [ln for ln in lines if '"mode":"cands"' in ln]
cands = []
for ln in lines:
    if '"cand"' in ln:
        cands.append(json.loads(ln))
if hdr:
    print(hdr[0][:500], flush=True)
timed = sorted([c for c in cands if c['ms'] > 0], key=lambda c: c['ms'])
print(f"returned {len(cands)} candidates, {len(timed)} timed ok", flush=True)
for c in timed[:8]:
    print(' fast:', c, flush=True)
for c in timed[-4:]:
    print(' slow:', c, flush=True)
if timed:
    pick = cands[0]
    rank = [i for i, c in enumerate(timed) if c['idx'] == pick['idx']]
    print(f"PICK idx {pick['idx']} ms {pick['ms']:.4f} timed-rank {rank} of {len(timed)}; "
          f"best {timed[0]['ms']:.4f}; pick/best {pick['ms']/timed[0]['ms']:.2f}x", flush=True)
print('WROTE', OUT, flush=True)
print('DONE', flush=True)
