#!/usr/bin/env python3
"""FP8-2000 session 7, state_bench1: STATE raw-lane (hipBLASLt) labs via
fp8bench + statebench. Per-group checkpointing to
~/fp8-2000-run-out/state_bench1.json. Groups: heur, batch552, batch553,
curve554, singles555, wssweep558, wssweep559, ws562, ws0_561, wsmin566,
wsdirty, wscanary, wsstreams, wsstreamsmix, wsplace, handles, reset,
capture, gnode, firstpick, sequences, restart637."""
import json, os, subprocess, time
t0 = time.time()
OUTD = os.path.expanduser('~/fp8-2000-run-out'); os.makedirs(OUTD, exist_ok=True)
OUT = f'{OUTD}/state_bench1.json'
R = {}
if os.path.exists(OUT):
    try: R = json.load(open(OUT))
    except Exception: R = {}
def prog(m):
    print(f'[{time.time()-t0:7.1f}s] {m}', flush=True)
    try: json.dump(R, open(OUT, 'w'), indent=1)
    except Exception as e: print('ckpt fail', e, flush=True)
def done(k): return k in R
FB = '~/fp8-hammer/fp8bench'
SB = '~/fp8-state/statebench'

def run(binary, args, timeout=900):
    r = subprocess.run([binary] + [str(a) for a in args], capture_output=True, text=True, timeout=timeout)
    recs = []
    for line in r.stdout.splitlines():
        line = line.strip()
        if line.startswith('{'):
            try: recs.append(json.loads(line))
            except Exception: pass
    return recs, r.returncode, r.stderr[-300:]

def one(binary, args, mode, timeout=900):
    recs, rc, err = run(binary, args, timeout)
    hits = [x for x in recs if x.get('mode') == mode]
    return hits[0] if hits else {'error': f'rc={rc} {err}', 'raw': recs[-1:] if recs else []}

# ---------- heur panel (feeds shape choice for ws legs) ----------
if not done('heur'):
    res = {}
    for fmt in ('e4m3', 'bf16'):
        for shape in ((512,512,512), (2048,2048,4096), (256,256,2048), (1024,1024,1024), (1,6656,4096)):
            res[f'{fmt}@{shape}'] = one(SB, ['heur', fmt, 'TN', *shape, 256], 'heur')
            c = res[f'{fmt}@{shape}'].get('candidates', [])
            prog(f"heur {fmt}@{shape}: ncand={len(c)} pick_ws={c[0]['workspace'] if c else None}")
    R['heur'] = res; prog('heur done')

# ---------- #552 batch x workspace ----------
if not done('batch552'):
    res = {}
    for shape, Bs in (((16,1,3), (1,100,10000,139776,200000)), ((128,128,4096), (1,100,1000,2000))):
        for ws in (0, 32, 256):
            for B in Bs:
                k = f'{shape}|ws{ws}|B{B}'
                res[k] = one(SB, ['batchws', 'e4m3', 'TN', *shape, B, ws], 'batchws')
                prog(f"552 {k}: pick={res[k].get('pick_index')} per={res[k].get('per_gemm_us')} err={res[k].get('error')}")
    R['batch552'] = res; prog('batch552 done')

# ---------- #553 batch across shapes (fp8bench batch) ----------
if not done('batch553'):
    res = {}
    plan = [((16,1,3), [(1,'full'),(100,'full'),(10000,'full'),(200000,'full')]),
            ((128,128,4096), [(1,'full'),(100,'full'),(1000,'full'),(10000,'bcast'),(100000,'bcast')]),
            ((512,512,512), [(1,'full'),(10,'full'),(100,'full'),(1000,'full')]),
            ((1024,1024,1024), [(1,'full'),(10,'full'),(100,'full'),(1000,'bcast')]),
            ((2048,2048,4096), [(1,'full'),(10,'full'),(50,'full')])]
    for shape, cells in plan:
        for B, sm in cells:
            k = f'{shape}|B{B}|{sm}'
            res[k] = one(FB, ['batch', 'e4m3', 'TN', *shape, B, sm], 'batch')
            prog(f"553 {k}: pick={res[k].get('pick_index')} per={res[k].get('per_gemm_us')} err={res[k].get('error')}")
    R['batch553'] = res; prog('batch553 done')

# ---------- #554 fine per-batch curve ----------
if not done('curve554'):
    res = {}
    for B in (1,2,3,5,8,13,21,34,55,89,100,144,200,300,500,1000,2000):
        res[f'B{B}'] = one(SB, ['batchws', 'e4m3', 'TN', 128,128,4096, B, 32], 'batchws')
        prog(f"554 B{B}: pick={res[f'B{B}'].get('pick_index')} per={res[f'B{B}'].get('per_gemm_us')}")
    R['curve554'] = res; prog('curve554 done')

# ---------- #555 singles (batched totals come from batch553/curve554) ----------
if not done('singles555'):
    res = {}
    for shape in ((128,128,4096), (512,512,512)):
        res[f'{shape}'] = one(FB, ['pick', 'e4m3', 'TN', *shape], 'pick')
        prog(f"555 single {shape}: pick_ms={res[f'{shape}'].get('pick_ms')}")
    R['singles555'] = res; prog('singles555 done')

# ---------- #558 fine workspace sweep ----------
if not done('wssweep558'):
    res = {}
    for shape in ((512,512,512), (2048,2048,4096), (256,256,2048)):
        for ws in (0,1,2,4,8,16,32,64,128,256):
            k = f'{shape}|ws{ws}'
            res[k] = one(FB, ['pick', 'e4m3', 'TN', *shape, '--ws', ws], 'pick')
            prog(f"558 {k}: pick={res[k].get('pick_index')} ms={res[k].get('pick_ms')}")
    R['wssweep558'] = res; prog('wssweep558 done')

# ---------- #559 FP8 vs BF16 workspace-to-fastest ----------
if not done('wssweep559'):
    res = {}
    for fmt in ('e4m3', 'bf16'):
        for shape in ((512,512,512), (2048,2048,4096)):
            for ws in (0,1,2,4,8,16,32,64,128,256):
                k = f'{fmt}@{shape}|ws{ws}'
                res[k] = one(FB, ['pick', fmt, 'TN', *shape, '--ws', ws], 'pick')
                prog(f"559 {k}: pick={res[k].get('pick_index')} ms={res[k].get('pick_ms')}")
    R['wssweep559'] = res; prog('wssweep559 done')

# ---------- #562 far-more workspace ----------
if not done('ws562'):
    res = {}
    for shape in ((512,512,512), (2048,2048,4096)):
        h = one(SB, ['heur', 'e4m3', 'TN', *shape, 256], 'heur')
        cands = h.get('candidates', [])
        w0 = cands[0]['workspace'] if cands else 0
        w0mb = max(1, (w0 + (1<<20) - 1)//(1<<20))
        res[f'{shape}|reported_bytes'] = w0
        for mult, tag in ((1,'1x'), (2,'2x'), (10,'10x')):
            k = f'{shape}|{tag}'
            res[k] = one(FB, ['pick', 'e4m3', 'TN', *shape, '--ws', w0mb*mult], 'pick')
            prog(f"562 {k} (ws={w0mb*mult}MB): pick={res[k].get('pick_index')} ms={res[k].get('pick_ms')}")
    R['ws562'] = res; prog('ws562 done')

# ---------- #561 zero workspace, raw lane ----------
if not done('ws0_561'):
    res = {}
    for fmt, shape in (('e4m3',(512,512,512)), ('e4m3',(2048,2048,4096)), ('bf16',(512,512,512))):
        k = f'{fmt}@{shape}'
        res[k] = one(FB, ['pick', fmt, 'TN', *shape, '--ws', 0], 'pick')
        prog(f"561 {k}: pick={res[k].get('pick_index')} err={res[k].get('error')} ncand={res[k].get('n_candidates')}")
    R['ws0_561'] = res; prog('ws0_561 done')

# ---------- #566 reported vs minimum usable workspace ----------
if not done('wsmin566'):
    res = {}
    for shape in ((512,512,512), (2048,2048,4096), (256,256,2048)):
        res[f'{shape}'] = one(SB, ['wsmin', 'e4m3', 'TN', *shape], 'wsmin')
        prog(f"566 {shape}: {res[f'{shape}']}")
    R['wsmin566'] = res; prog('wsmin566 done')

# ---------- #564 / #627 dirty workspace ----------
if not done('wsdirty'):
    res = {}
    for shape in ((512,512,512), (2048,2048,4096)):
        for arm in ('nan', 'rand', 'prev'):
            k = f'{shape}|{arm}'
            res[k] = one(SB, ['wsdirty', 'e4m3', 'TN', *shape, arm], 'wsdirty')
            prog(f"wsdirty {k}: rel_vs_zeroed={res[k].get('rel_vs_zeroed')} bit={res[k].get('bitwise_equal')} st={res[k].get('run_status')}")
    R['wsdirty'] = res; prog('wsdirty done')

# ---------- #628 canary ----------
if not done('wscanary'):
    res = {}
    for shape in ((512,512,512), (2048,2048,4096), (256,256,2048)):
        res[f'{shape}'] = one(SB, ['wscanary', 'e4m3', 'TN', *shape], 'wscanary')
        prog(f"628 {shape}: changed={res[f'{shape}'].get('canary_bytes_changed')} ws={res[f'{shape}'].get('reported_ws')}")
    R['wscanary'] = res; prog('wscanary done')

# ---------- #565 shared workspace, two streams ----------
if not done('wsstreams'):
    res = {}
    for shape in ((1024,1024,1024), (2048,2048,4096)):
        for mode in ('shared', 'separate'):
            k = f'{shape}|{mode}'
            res[k] = one(SB, ['wsstreams', 'e4m3', 'TN', *shape, mode], 'wsstreams')
            prog(f"565 {k}: rel1={res[k].get('rel_stream1_vs_solo')} rel2={res[k].get('rel_stream2_vs_solo')} wall={res[k].get('conc_wall_ms')} solo={res[k].get('sum_solo_ms')}")
    R['wsstreams'] = res; prog('wsstreams done')

# ---------- #629 FP8 + BF16 sharing one workspace ----------
if not done('wsstreamsmix'):
    R['wsstreamsmix'] = one(SB, ['wsstreamsmix', 'e4m3', 'TN', 1024,1024,1024], 'wsstreamsmix')
    prog(f"629: {R['wsstreamsmix']}")

# ---------- #626 workspace placement ----------
if not done('wsplace'):
    res = {}
    for order in ('wsfirst', 'datafirst'):
        res[order] = one(SB, ['wsplace', 'e4m3', 'TN', 512,512,512, order], 'wsplace')
        prog(f"626 {order}: ms={res[order].get('ms')} below={res[order].get('ws_below_all_data')}")
    R['wsplace'] = res; prog('wsplace done')

# ---------- #596/#597/#598 handles ----------
if not done('handles'):
    res = {}
    for shape in ((512,512,512), (2048,2048,4096)):
        res[f'{shape}'] = one(SB, ['handles', 'e4m3', 'TN', *shape], 'handles')
        prog(f"handles {shape}: {res[f'{shape}']}")
    R['handles'] = res; prog('handles done')

# ---------- #649 device reset ----------
if not done('reset'):
    recs, rc, err = run(SB, ['reset', 'e4m3', 'TN', 512,512,512], timeout=600)
    hits = [x for x in recs if x.get('mode') == 'reset']
    R['reset'] = {'rec': hits[0] if hits else {'error': f'rc={rc} {err}'}, 'rc': rc}
    prog(f"649 reset: rc={rc} {R['reset']['rec']}")

# ---------- #585/#589/#616/#636 raw graph capture ----------
if not done('capture'):
    res = {}
    for cm in ('global', 'thread', 'relaxed'):
        for ws in (0, 32):
            k = f'{cm}|ws{ws}'
            res[k] = one(SB, ['capture', 'e4m3', 'TN', 512,512,512, cm, ws], 'capture', timeout=600)
            prog(f"capture {k}: begin={res[k].get('begin_status')} end={res[k].get('end_status')} nodes={res[k].get('n_nodes')} replay_rel={res[k].get('replay_rel_l2')}")
    res['global|ws256'] = one(SB, ['capture', 'e4m3', 'TN', 512,512,512, 'global', 256], 'capture', timeout=600)
    R['capture'] = res; prog('capture done')

# ---------- #635 graph node param update ----------
if not done('gnode'):
    R['gnode'] = one(SB, ['gnode', 'e4m3', 'TN', 512,512,512], 'gnode', timeout=600)
    prog(f"635 gnode: {R['gnode']}")

# ---------- #574/#579 first-call, fresh process per cell ----------
if not done('firstpick'):
    res = {}
    for shape in ((128,128,128), (512,512,512), (2048,2048,4096)):
        res[f'{shape}'] = one(SB, ['firstpick', 'e4m3', 'TN', *shape], 'firstpick')
        prog(f"firstpick {shape}: heur_ms={res[f'{shape}'].get('heuristic_wall_ms')} first_ms={res[f'{shape}'].get('first_run_wall_ms')} steady={res[f'{shape}'].get('steady_ms')}")
    R['firstpick'] = res; prog('firstpick done')

# ---------- sequences via fp8bench run files ----------
def runfile(name, cells, timeout=1200):
    path = os.path.expanduser(f'~/fp8-state/{name}.txt')
    with open(path, 'w') as f:
        for c in cells: f.write(' '.join(str(x) for x in c) + '\n')
    recs, rc, err = run(FB, ['run', path], timeout)
    return recs, rc, err

if not done('sequences'):
    res = {}
    T = ('e4m3', 'TN', 256, 256, 2048)
    A = ('e4m3', 'TN', 512, 512, 512)
    B = ('e4m3', 'TN', 1024, 1024, 1024)
    recs, rc, _ = runfile('seq603a', [['pickidx', *T]])
    res['603_alone'] = [x for x in recs if x.get('mode') == 'pickidx']
    recs, rc, _ = runfile('seq603b', [['pickidx', *A], ['pickidx', *B], ['pickidx', *T]])
    res['603_after'] = [x for x in recs if x.get('mode') == 'pickidx']
    prog(f"603: alone={res['603_alone']} after={res['603_after']}")
    recs, _, _ = runfile('seq639alt', [['pickidx', *A], ['pickidx', *B]] * 4)
    res['639_alternating'] = [x.get('pick_index') for x in recs if x.get('mode') == 'pickidx']
    recs, _, _ = runfile('seq639blk', [['pickidx', *A]] * 4 + [['pickidx', *B]] * 4)
    res['639_blocked'] = [x.get('pick_index') for x in recs if x.get('mode') == 'pickidx']
    prog(f"639: alt={res['639_alternating']} blk={res['639_blocked']}")
    recs, _, _ = runfile('seq638a', [['pickidx', *T]] * 30)
    res['638_valley'] = [x.get('pick_index') for x in recs if x.get('mode') == 'pickidx']
    recs, _, _ = runfile('seq638b', [['pickidx', 'e5m2', 'TT', 1, 6656, 4096]] * 30)
    res['638_tt'] = [x.get('pick_index') for x in recs if x.get('mode') == 'pickidx']
    prog(f"638: valley set={sorted(set(res['638_valley']))} tt set={sorted(set(res['638_tt']))}")
    crowd = [['pickidx', *T]]
    for i in range(60):
        crowd.append(['pick', 'e4m3', 'TN', 64 + 16*i, 128, 256])
    crowd.append(['pickidx', *T])
    crowd.append(['pick', *T])
    recs, _, _ = runfile('seq604', crowd)
    res['604_pickidx'] = [x.get('pick_index') for x in recs if x.get('mode') == 'pickidx']
    res['604_repick'] = [x for x in recs if x.get('mode') == 'pick' and x.get('M') == 256 and x.get('K') == 2048]
    prog(f"604: pickidx={res['604_pickidx']} repick={res['604_repick']}")
    recs, _, _ = runfile('seq644', [['pick', 'e4m3', 'TN', 512,512,512, '--fill', 'wide'],
                                    ['pick', 'e4m3', 'TN', 512,512,512, '--fill', 'dyadic']])
    res['644_cells'] = [x for x in recs if x.get('mode') == 'pick']
    prog(f"644: {res['644_cells']}")
    recs, _, _ = runfile('seq640', [['degen', 'e4m3', 'TN', 'm0'],
                                    ['pick', 'e4m3', 'TN', 512,512,512]])
    res['640_degen'] = [x for x in recs if x.get('mode') == 'degen']
    res['640_pick'] = [x for x in recs if x.get('mode') == 'pick']
    prog(f"640: degen stages={[(x.get('stage'), x.get('status')) for x in res['640_degen']]} pick={res['640_pick']}")
    R['sequences'] = res; prog('sequences done')

# ---------- #637 restart pick agreement ----------
if not done('restart637'):
    res = {}
    for shape in ((512,512,512), (256,256,2048)):
        idxs = []
        for i in range(10):
            r = one(FB, ['pickidx', 'e4m3', 'TN', *shape], 'pickidx')
            idxs.append(r.get('pick_index'))
        res[f'{shape}'] = idxs
        prog(f"637 {shape}: {idxs}")
    R['restart637'] = res; prog('restart637 done')

prog('state_bench1 COMPLETE')
