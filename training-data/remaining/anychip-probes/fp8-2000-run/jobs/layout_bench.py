#!/usr/bin/env python3
"""FP8-2000 session 6, layout_bench: fp8bench (raw hipBLASLt) LAYOUT cells.
Results -> ~/fp8-2000-run-out/layout_bench.json, checkpointed per group."""
import json, os, subprocess, time
t0 = time.time()
OUTD = os.path.expanduser('~/fp8-2000-run-out'); os.makedirs(OUTD, exist_ok=True)
OUT = f'{OUTD}/layout_bench.json'
R = {}
if os.path.exists(OUT):
    try: R = json.load(open(OUT))
    except Exception: R = {}
def prog(m):
    print(f'[{time.time()-t0:7.1f}s] {m}', flush=True)
    try: json.dump(R, open(OUT, 'w'), indent=1)
    except Exception as e: print('ckpt fail', e, flush=True)
def done(k): return k in R
B = '~/fp8-hammer/fp8bench'

def run(args, timeout=900):
    r = subprocess.run([B] + args, capture_output=True, text=True, timeout=timeout)
    recs = []
    for line in r.stdout.splitlines():
        line = line.strip()
        if line.startswith('{'):
            try: recs.append(json.loads(line))
            except Exception: pass
    return recs, r.returncode, r.stderr[-300:]

def pick(fmt, lay, M, N, K, extra=()):
    recs, rc, err = run(['pick', fmt, lay, str(M), str(N), str(K)] + list(extra))
    p = [x for x in recs if x.get('mode') == 'pick']
    if not p: return {'error': f'rc={rc} {err}', 'raw_tail': str(recs[-1:])}
    p = p[0]
    return {'pick_index': p['pick_index'], 'pick_ms': p['pick_ms'], 'best_index': p['best_index'],
            'best_ms': p['best_ms'], 'ratio': p['ratio'], 'n_candidates': p['n_candidates'],
            'pick_rel_l2': p['pick_rel_l2'], 'dout': p['dout']}

# ---- orientations #441-443 ----
if not done('orientations'):
    res = {}
    for shape in ((512, 512, 512), (2048, 2048, 4096), (256, 4096, 1024)):
        for lay in ('NN', 'NT', 'TN', 'TT'):
            res[f'{lay}@{shape}'] = pick('e4m3', lay, *shape)
            prog(f"orient {lay}@{shape} pick_ms={res[f'{lay}@{shape}'].get('pick_ms')} ratio={res[f'{lay}@{shape}'].get('ratio')}")
    R['orientations'] = res; prog('orientations done')

# ---- ldpad #452-455 ----
if not done('ldpad'):
    res = {}
    for fmt in ('e4m3', 'bf16'):
        for side in ('padA', 'padB'):
            for pad in (0, 1, 8, 16, 24, 32):
                args = ['ldpad', fmt, 'TN', '1024', '1024', '1024',
                        '--padA', str(pad if side == 'padA' else 0), '--padB', str(pad if side == 'padB' else 0)]
                recs, rc, err = run(args)
                p = [x for x in recs if x.get('mode') == 'ldpad']
                res[f'{fmt}_{side}={pad}'] = p[0] if p else {'error': f'rc={rc} {err}'}
                prog(f"ldpad {fmt} {side}={pad} -> {res[f'{fmt}_{side}={pad}']}")
    R['ldpad'] = res; prog('ldpad done')

# ---- batch #462/#463 context ----
if not done('batch'):
    res = {}
    for stride in ('full', 'bcast'):
        recs, rc, err = run(['batch', 'e4m3', 'TN', '256', '256', '256', '8', stride])
        p = [x for x in recs if x.get('mode') == 'batch']
        res[stride] = p[0] if p else {'error': f'rc={rc} {err}'}
        prog(f'batch {stride} -> {res[stride]}')
    R['batch'] = res; prog('batch done')

# ---- skinny / tall / deep #480-482 ----
if not done('families'):
    res = {}
    shapes = {'skinnyN': (2048, 64, 2048), 'tallM': (8192, 256, 512),
              'deepK512': (256, 256, 512), 'deepK8192': (256, 256, 8192), 'deepK65536': (256, 256, 65536)}
    for nm, shape in shapes.items():
        for lay in ('NN', 'NT', 'TN', 'TT'):
            res[f'{lay}@{nm}'] = pick('e4m3', lay, *shape)
            prog(f"fam {lay}@{nm} pick_ms={res[f'{lay}@{nm}'].get('pick_ms')}")
    R['families'] = res; prog('families done')

# ---- odd shapes #516/#517 ----
if not done('odd'):
    res = {}
    for nm, shape in (('even2048', (2048, 2048, 2048)), ('odd2047', (2047, 2047, 2047)),
                      ('K4096', (2048, 2048, 4096)), ('K4095', (2048, 2048, 4095))):
        res[nm] = pick('e4m3', 'TN', *shape)
        prog(f'odd {nm} -> pick_ms={res[nm].get("pick_ms")} ratio={res[nm].get("ratio")}')
    R['odd'] = res; prog('odd done')

# ---- splitk #518/#519 ----
if not done('splitk'):
    res = {}
    for chunks in (1, 2, 4, 8):
        recs, rc, err = run(['splitk', 'e4m3', '256', '256', '16384', str(chunks), 'fp32'])
        p = [x for x in recs if x.get('mode') == 'splitk']
        res[f'fp32_chunks{chunks}'] = p[0] if p else {'error': f'rc={rc} {err}'}
        prog(f'splitk fp32 x{chunks} -> {res[f"fp32_chunks{chunks}"]}')
    recs, rc, err = run(['splitk', 'e4m3', '256', '256', '16384', '4', 'fp16'])
    p = [x for x in recs if x.get('mode') == 'splitk']
    res['fp16_chunks4'] = p[0] if p else {'error': f'rc={rc} {err}'}
    prog(f'splitk fp16 x4 -> {res["fp16_chunks4"]}')
    R['splitk'] = res; prog('splitk done')

# ---- degen alias #538/#539 library evidence ----
if not done('degen_alias'):
    res = {}
    for case in ('aliasA', 'aliasB'):
        recs, rc, err = run(['degen', 'e4m3', 'TN', case])
        res[case] = {'stages': [(x.get('stage'), x.get('status')) for x in recs if x.get('mode') == 'degen'],
                     'final': recs[-1] if recs else None, 'rc': rc}
        prog(f'degen {case} -> {res[case]["final"]}')
    R['degen_alias'] = res; prog('degen done')

prog('LAYOUT BENCH DONE')
