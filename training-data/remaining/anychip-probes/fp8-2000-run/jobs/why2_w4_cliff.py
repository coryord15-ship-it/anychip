#!/usr/bin/env python3
"""WHY phase session 2 — W4: FP32 NN batch cliff at exactly B=139,776
(wave-2 #38). Fine B sweep on the cliff shape (16x1x3), candidate lists
either side of the cliff, workspace arm, and neighbour shapes: is
139,776 a shape-keyed tuned entry or a global constant?"""
import os, subprocess, json
BIN = os.path.expanduser('~/why-phase/batchbench')
OUT = os.path.expanduser('~/fp8-2000-run-out/why2_w4.json')
recs = []

def run(args, tag):
    r = subprocess.run([BIN] + args, capture_output=True, text=True, timeout=2400)
    lines = []
    for ln in r.stdout.splitlines():
        if ln.startswith('{'):
            try:
                lines.append(json.loads(ln))
            except Exception:
                pass
    print(tag, f'({len(lines)} json lines)', flush=True)
    for d in lines:
        d['_tag'] = tag
        recs.append(d)
        if 'pick' in d and 'us_per_gemm' in d:
            print(f"  B={d['B']}: pick {d['pick']} ws {d['pick_ws']} "
                  f"{d['us_per_gemm']:.5f} us/gemm n={d['n']}", flush=True)
        elif 'list' in d:
            print(f"  B={d['B']}: list {d['list'][:6]}... n={d['n']}", flush=True)
    with open(OUT, 'w') as f:
        json.dump(recs, f, indent=1)
    return lines

print('--- main sweep: fp32 NN 16x1x3 ---', flush=True)
BS = ('1,16,256,1024,4096,16384,65536,100000,120000,130000,135000,138000,'
      '139000,139500,139700,139760,139770,139775,139776,139777,139780,139800,'
      '139900,140000,140500,141000,145000,160000,200000,262144')
run(['bsweep', 'fp32', 'NN', '16', '1', '3', BS], 'main')
print('--- candidate lists either side of the cliff ---', flush=True)
run(['bpick', 'fp32', 'NN', '16', '1', '3', '139775', '--want', '24'], 'below')
run(['bpick', 'fp32', 'NN', '16', '1', '3', '139776', '--want', '24'], 'at')
run(['bpick', 'fp32', 'NN', '16', '1', '3', '139776', '--want', '24', '--ws', '0'], 'at_ws0')
run(['bpick', 'fp32', 'NN', '16', '1', '3', '65536', '--want', '24'], 'b65536')
print('--- neighbour shapes: pick at B in {65536,139775,139776,139777,262144} ---', flush=True)
NB = '65536,139775,139776,139777,262144'
for (m, n, k) in [(32, 1, 3), (16, 2, 3), (16, 1, 4), (8, 1, 3), (16, 1, 6), (24, 1, 3), (16, 1, 3)]:
    run(['bsweep', 'fp32', 'NN', str(m), str(n), str(k), NB], f'nb{m}x{n}x{k}')
for fmt in ('fp16', 'bf16'):
    run(['bsweep', fmt, 'NN', '16', '1', '3', NB], f'nb{fmt}')
print('WROTE', OUT, flush=True)
print('DONE', flush=True)
