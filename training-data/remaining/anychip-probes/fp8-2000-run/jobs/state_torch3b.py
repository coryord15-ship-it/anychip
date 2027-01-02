#!/usr/bin/env python3
"""FP8-2000 session 7, state_torch3b: STATE process / env / tooling arms.
Checkpointed to ~/fp8-2000-run-out/state_torch3b.json."""
import os, sys
VP = os.path.expanduser('~/torch211-venv')
if os.path.realpath(sys.prefix) != os.path.realpath(VP):
    os.execv(os.path.join(VP, 'bin', 'python'), [os.path.join(VP, 'bin', 'python')] + sys.argv)
import json, subprocess, time
import torch
t0 = time.time()
OUTD = os.path.expanduser('~/fp8-2000-run-out'); os.makedirs(OUTD, exist_ok=True)
OUT = f'{OUTD}/state_torch3b.json'
R = {}
if os.path.exists(OUT):
    try: R = json.load(open(OUT))
    except Exception: R = {}
def prog(m):
    print(f'[{time.time()-t0:7.1f}s] {m}', flush=True)
    try: json.dump(R, open(OUT, 'w'), indent=1)
    except Exception: pass
def done(k): return k in R
dev = 'cuda'; E4 = torch.float8_e4m3fn
torch.manual_seed(7)
FB = '~/fp8-hammer/fp8bench'
SB = '~/fp8-state/statebench'
PY = os.path.join(VP, 'bin', 'python')
ST = os.path.expanduser('~/fp8-state'); os.makedirs(ST, exist_ok=True)

def mk(M, N, K, seed=1):
    g = torch.Generator(device=dev).manual_seed(seed)
    a = (torch.randn(M, K, generator=g, device=dev) * 0.5).to(E4).contiguous()
    b = (torch.randn(N, K, generator=g, device=dev) * 0.5).to(E4).contiguous()
    return a, b, torch.tensor([0.05], device=dev), torch.tensor([0.05], device=dev)
def smm(a, b, sa, sb):
    return torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32)
def evtime(fn, reps=5, warm=2):
    ts = []
    for i in range(warm + reps):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        if i >= warm: ts.append(s.elapsed_time(e))
    ts.sort(); return ts[len(ts)//2]
def runj(binary, args, env=None, timeout=600):
    e = dict(os.environ)
    if env: e.update(env)
    r = subprocess.run([binary] + [str(x) for x in args], capture_output=True, text=True, timeout=timeout, env=e)
    recs = []
    for line in r.stdout.splitlines():
        line = line.strip()
        if line.startswith('{'):
            try: recs.append(json.loads(line))
            except Exception: pass
    return recs, r

# ---------- #576 raw-lane orientation firstpicks ----------
if not done('s576raw'):
    res = {}
    for lay in ('NN', 'NT', 'TN', 'TT'):
        recs, r = runj(SB, ['firstpick', 'e4m3', lay, 512, 512, 512])
        h = [x for x in recs if x.get('mode') == 'firstpick']
        res[lay] = h[0] if h else {'error': f'rc={r.returncode}', 'stderr': r.stderr[-200:]}
        prog(f"576raw {lay}: {res[lay]}")
    R['s576raw'] = res; prog('s576raw done')

# ---------- #578 Triton cache-dir arms (file-based) ----------
if not done('s578'):
    script = os.path.join(ST, 'triton578.py')
    with open(script, 'w') as f:
        f.write(
            "import time, torch, triton, triton.language as tl\n"
            "@triton.jit\n"
            "def k(pa, pb, pc, M, N, K, sam, sak, sbn, sbk, scm, scn, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):\n"
            "    pm = tl.program_id(0); pn = tl.program_id(1)\n"
            "    rm = pm*BM + tl.arange(0, BM); rn = pn*BN + tl.arange(0, BN); rk = tl.arange(0, BK)\n"
            "    acc = tl.zeros((BM, BN), dtype=tl.float32)\n"
            "    for kk in range(0, K, BK):\n"
            "        a = tl.load(pa + rm[:, None]*sam + (kk+rk)[None, :]*sak)\n"
            "        b = tl.load(pb + rn[None, :]*sbn + (kk+rk)[:, None]*sbk)\n"
            "        acc += tl.dot(a, b)\n"
            "    tl.store(pc + rm[:, None]*scm + rn[None, :]*scn, acc)\n"
            "E4=torch.float8_e4m3fn\n"
            "g=torch.Generator(device='cuda').manual_seed(1)\n"
            "a=(torch.randn(512,512,generator=g,device='cuda')*0.5).to(E4).contiguous()\n"
            "b=(torch.randn(512,512,generator=g,device='cuda')*0.5).to(E4).contiguous()\n"
            "o=torch.empty(512,512,device='cuda',dtype=torch.float32)\n"
            "torch.cuda.synchronize(); w=time.perf_counter()\n"
            "k[(8,8)](a,b,o,512,512,512,a.stride(0),a.stride(1),b.stride(0),b.stride(1),o.stride(0),o.stride(1),BM=64,BN=64,BK=64)\n"
            "torch.cuda.synchronize(); print('FIRST_CALL_MS', round((time.perf_counter()-w)*1000,3))\n"
        )
    arms = {}
    for tag, cdir in (('cold', ST + '/tc-cold'), ('warm1', ST + '/tc-warm'), ('warm2', ST + '/tc-warm')):
        r = subprocess.run([PY, script], capture_output=True, text=True, timeout=600,
                           env=dict(os.environ, TRITON_CACHE_DIR=cdir))
        line = [x for x in r.stdout.splitlines() if 'FIRST_CALL_MS' in x]
        arms[tag] = line[0] if line else f'rc={r.returncode} err={r.stderr[-200:]}'
        prog(f"578 {tag}: {arms[tag]}")
    R['s578'] = arms; prog('s578 done')

# ---------- #595 diag: sync-before + clocks ----------
if not done('s595diag'):
    a, b, sa, sb = mk(512, 512, 512, seed=51)
    xb = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
    wb = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
    def smi_clock():
        try:
            out = subprocess.run(['rocm-smi', '--showclocks'], capture_output=True, text=True, timeout=30).stdout
            return ' | '.join(x.strip() for x in out.splitlines() if 'sclk' in x.lower() or 'mclk' in x.lower())[:200]
        except Exception as ex:
            return f'smi fail {ex}'[:80]
    res = {'clock_before': smi_clock()}
    vals_sync, vals_nosync = [], []
    for rep in range(4):
        for _ in range(10): xb @ wb
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(); smm(a, b, sa, sb); e.record(); torch.cuda.synchronize()
        vals_sync.append(round(s.elapsed_time(e), 4))
        for _ in range(10): xb @ wb
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(); smm(a, b, sa, sb); e.record(); torch.cuda.synchronize()
        vals_nosync.append(round(s.elapsed_time(e), 4))
    res['after_burst_synced_first_ms'] = vals_sync
    res['after_burst_unsynced_first_ms'] = vals_nosync
    res['clock_after'] = smi_clock()
    res['steady_ms'] = evtime(lambda: smm(a, b, sa, sb), reps=5)
    prog(f"595diag: {res}")
    R['s595diag'] = res; prog('s595diag done')

# ---------- #591 rotating batch sizes (fp8bench run file) ----------
if not done('s591'):
    def runfile(name, cells):
        path = os.path.join(ST, name + '.txt')
        with open(path, 'w') as f:
            for c in cells: f.write(' '.join(str(x) for x in c) + '\n')
        recs, r = runj(FB, ['run', path], timeout=900)
        return [x for x in recs if x.get('mode') == 'batch']
    same = runfile('s591same', [['batch', 'e4m3', 'TN', 128, 128, 4096, 32, 'full']] * 20)
    rot = []
    for B in (16, 32, 64, 128):
        rot += [['batch', 'e4m3', 'TN', 128, 128, 4096, B, 'full']] * 5
    rot = runfile('s591rot', rot)
    R['s591'] = {'same_B32_batch_ms': [x.get('batch_ms') for x in same],
                 'rotating_batch_ms': [(x.get('B'), x.get('batch_ms')) for x in rot],
                 'same_picks': sorted(set(x.get('pick_index') for x in same)),
                 'rotating_picks': [(x.get('B'), x.get('pick_index')) for x in rot]}
    prog(f"591: same picks={R['s591']['same_picks']} same ms[:5]={[round(x,4) for x in R['s591']['same_B32_batch_ms'][:5]]}")
    prog(f"591: rotating={R['s591']['rotating_picks']}")

# ---------- #593 raw-lane format alternation (run file) ----------
if not done('s593'):
    def runfile(name, cells):
        path = os.path.join(ST, name + '.txt')
        with open(path, 'w') as f:
            for c in cells: f.write(' '.join(str(x) for x in c) + '\n')
        recs, r = runj(FB, ['run', path], timeout=900)
        return [x for x in recs if x.get('mode') == 'pickidx']
    alt = runfile('s593alt', [['pickidx', 'e4m3', 'TN', 512, 512, 512], ['pickidx', 'bf16', 'TN', 512, 512, 512]] * 6)
    pure8 = runfile('s593p8', [['pickidx', 'e4m3', 'TN', 512, 512, 512]] * 6)
    pureb = runfile('s593pb', [['pickidx', 'bf16', 'TN', 512, 512, 512]] * 6)
    R['s593'] = {'alternating': [(x.get('fmt'), x.get('pick_index')) for x in alt],
                 'pure_e4m3': [x.get('pick_index') for x in pure8],
                 'pure_bf16': [x.get('pick_index') for x in pureb]}
    prog(f"593: {R['s593']}")

# ---------- #607 env arms before process start ----------
if not done('s607'):
    res = {}
    shapes = [(512, 512, 512), (256, 256, 2048), (2048, 2048, 4096)]
    arms = {'unset': {}, 'GSU0': {'TENSILE_AUTO_GSU_ALGO': '0'}, 'GSU1': {'TENSILE_AUTO_GSU_ALGO': '1'},
            'TUNE0': {'HIPBLASLT_TUNING_MODE': '0'}, 'TUNE1': {'HIPBLASLT_TUNING_MODE': '1'}}
    for tag, env in arms.items():
        picks = {}
        for shape in shapes:
            recs, r = runj(FB, ['pickidx', 'e4m3', 'TN', *shape], env=env)
            h = [x for x in recs if x.get('mode') == 'pickidx']
            picks[str(shape)] = h[0].get('pick_index') if h else f'rc={r.returncode}'
        res[tag] = picks
        prog(f"607 {tag}: {picks}")
    recs, r = runj(SB, ['firstpick', 'e4m3', 'TN', 512, 512, 512], env={'HIPBLASLT_TUNING_MODE': '1'})
    h = [x for x in recs if x.get('mode') == 'firstpick']
    res['firstpick_TUNE1'] = h[0] if h else {'error': f'rc={r.returncode}'}
    prog(f"607 firstpick TUNE1: {res['firstpick_TUNE1']}")
    R['s607'] = res; prog('s607 done')

# ---------- #608 env flip after load ----------
if not done('s608'):
    res = {}
    for var, val in (('TENSILE_AUTO_GSU_ALGO', '0'), ('HIPBLASLT_TUNING_MODE', '1')):
        recs, r = runj(SB, ['envflip', 'e4m3', 'TN', 512, 512, 512, var, val])
        h = [x for x in recs if x.get('mode') == 'envflip']
        res[var] = h[0] if h else {'error': f'rc={r.returncode}', 'stderr': r.stderr[-200:]}
        prog(f"608 {var}={val}: {res[var]}")
    R['s608'] = res; prog('s608 done')

# ---------- #605 side hipBLASLt builds ----------
if not done('s605'):
    res = {}
    for d in ('hipblaslt-gfx1201-install', 'hipblaslt-gfx1201-patched', 'hipblaslt-override'):
        p = os.path.expanduser('~/' + d)
        found = []
        for root, dirs, files in os.walk(p):
            for fn in files:
                if 'hipblaslt' in fn and ('.so' in fn): found.append(os.path.join(root, fn))
        res[d] = found[:4]
    prog(f"605 libs: {res}")
    libdir = None
    for d, found in res.items():
        for f in found:
            if f.endswith('.so') or '.so.' in f:
                libdir = os.path.dirname(f); break
        if libdir: break
    res['chosen_libdir'] = libdir
    if libdir:
        r = subprocess.run(['bash', '-c', f'LD_LIBRARY_PATH={libdir} ldd {FB} | grep -i blas'], capture_output=True, text=True, timeout=60)
        res['ldd_with_libdir'] = r.stdout.strip()[:300]
        r = subprocess.run(['bash', '-c', f'ldd {FB} | grep -i blas'], capture_output=True, text=True, timeout=60)
        res['ldd_system'] = r.stdout.strip()[:300]
        picks = {}
        for shape in ((512, 512, 512), (256, 256, 2048), (2048, 2048, 4096), (1024, 1024, 1024)):
            recs, rr = runj(FB, ['pickidx', 'e4m3', 'TN', *shape], env={'LD_LIBRARY_PATH': libdir})
            h = [x for x in recs if x.get('mode') == 'pickidx']
            picks[str(shape)] = h[0].get('pick_index') if h else f'rc={rr.returncode}'
        res['side_build_picks'] = picks
        prog(f"605 side picks: {picks}")
    R['s605'] = res; prog('s605 done')

# ---------- helper subprocess scripts ----------
TIMED = os.path.join(ST, 'timed_proc.py')
with open(TIMED, 'w') as f:
    f.write(
        "import time, torch\n"
        "E4=torch.float8_e4m3fn\n"
        "g=torch.Generator(device='cuda').manual_seed(1)\n"
        "a=(torch.randn(512,512,generator=g,device='cuda')*0.5).to(E4).contiguous()\n"
        "b=(torch.randn(512,512,generator=g,device='cuda')*0.5).to(E4).contiguous()\n"
        "sa=torch.tensor([0.05],device='cuda'); sb=torch.tensor([0.05],device='cuda')\n"
        "torch.cuda.synchronize(); ts=[]\n"
        "for i in range(8):\n"
        "    s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)\n"
        "    s.record(); torch._scaled_mm(a,b.t(),scale_a=sa,scale_b=sb,out_dtype=torch.float32); e.record(); torch.cuda.synchronize()\n"
        "    ts.append(round(s.elapsed_time(e),4))\n"
        "print('CALLS', ts)\n")
BURNER = os.path.join(ST, 'burner.py')
with open(BURNER, 'w') as f:
    f.write(
        "import sys, time, torch\n"
        "E4=torch.float8_e4m3fn\n"
        "g=torch.Generator(device='cuda').manual_seed(2)\n"
        "a=(torch.randn(1024,1024,generator=g,device='cuda')*0.5).to(E4).contiguous()\n"
        "b=(torch.randn(1024,1024,generator=g,device='cuda')*0.5).to(E4).contiguous()\n"
        "sa=torch.tensor([0.05],device='cuda'); sb=torch.tensor([0.05],device='cuda')\n"
        "dur=float(sys.argv[1]) if len(sys.argv)>1 else 20\n"
        "t0=time.time(); n=0\n"
        "while time.time()-t0 < dur:\n"
        "    torch._scaled_mm(a,b.t(),scale_a=sa,scale_b=sb,out_dtype=torch.float32); n+=1\n"
        "torch.cuda.synchronize(); print('BURNED', n)\n")

# ---------- #612 process started cold vs under load ----------
if not done('s612'):
    r = subprocess.run([PY, TIMED], capture_output=True, text=True, timeout=600)
    solo = [x for x in r.stdout.splitlines() if 'CALLS' in x]
    burn = subprocess.Popen([PY, BURNER, '25'], stdout=subprocess.PIPE, text=True)
    time.sleep(3)
    r2 = subprocess.run([PY, TIMED], capture_output=True, text=True, timeout=600)
    under = [x for x in r2.stdout.splitlines() if 'CALLS' in x]
    burn.wait(timeout=120)
    R['s612'] = {'solo_process': solo, 'under_load_process': under}
    prog(f"612: solo={solo} under={under}")

# ---------- #613 competing process ----------
if not done('s613'):
    a, b, sa, sb = mk(1024, 1024, 1024, seed=3)
    base = evtime(lambda: smm(a, b, sa, sb), reps=7)
    burn = subprocess.Popen([PY, BURNER, '20'], stdout=subprocess.PIPE, text=True)
    time.sleep(3)
    during = evtime(lambda: smm(a, b, sa, sb), reps=7)
    recs, r = runj(FB, ['pickidx', 'e4m3', 'TN', 1024, 1024, 1024])
    h = [x for x in recs if x.get('mode') == 'pickidx']
    out = burn.communicate(timeout=120)
    after = evtime(lambda: smm(a, b, sa, sb), reps=7)
    R['s613'] = {'base_ms': base, 'during_competitor_ms': during, 'after_ms': after,
                 'pickidx_during': h[0].get('pick_index') if h else f'rc={r.returncode}',
                 'burner_out': out[0].strip()[:80]}
    prog(f"613: {R['s613']}")

# ---------- #614 most of VRAM held by another process ----------
if not done('s614'):
    HOLDER = os.path.join(ST, 'holder.py')
    with open(HOLDER, 'w') as f:
        f.write(
            "import sys, time, torch\n"
            "tot=torch.cuda.get_device_properties(0).total_memory\n"
            "x=torch.empty(int(tot*0.80), dtype=torch.uint8, device='cuda')\n"
            "print('READY', x.data_ptr(), flush=True)\n"
            "time.sleep(25)\n")
    a, b, sa, sb = mk(512, 512, 512, seed=4)
    base = evtime(lambda: smm(a, b, sa, sb), reps=7)
    recs, r = runj(SB, ['heur', 'e4m3', 'TN', 512, 512, 512, 256])
    hbase = [x for x in recs if x.get('mode') == 'heur']
    hold = subprocess.Popen([PY, HOLDER], stdout=subprocess.PIPE, text=True)
    ready = hold.stdout.readline()
    during = evtime(lambda: smm(a, b, sa, sb), reps=7)
    recs, r = runj(SB, ['heur', 'e4m3', 'TN', 512, 512, 512, 256])
    hdur = [x for x in recs if x.get('mode') == 'heur']
    hold.terminate(); hold.wait(timeout=60)
    def top(h):
        if not h: return None
        c = h[0].get('candidates', [])
        return {'n': h[0].get('n_candidates'), 'pick': c[0]['index'] if c else None, 'pick_ws': c[0]['workspace'] if c else None}
    R['s614'] = {'holder_ready': ready.strip()[:80], 'base_ms': base, 'during_ms': during,
                 'heur_base': top(hbase), 'heur_during': top(hdur)}
    prog(f"614: {R['s614']}")

# ---------- #615 two processes capturing graphs ----------
if not done('s615'):
    CAP = os.path.join(ST, 'capture_proc.py')
    with open(CAP, 'w') as f:
        f.write(
            "import time, torch\n"
            "E4=torch.float8_e4m3fn\n"
            "g=torch.Generator(device='cuda').manual_seed(9)\n"
            "a=(torch.randn(512,512,generator=g,device='cuda')*0.5).to(E4).contiguous()\n"
            "b=(torch.randn(512,512,generator=g,device='cuda')*0.5).to(E4).contiguous()\n"
            "sa=torch.tensor([0.05],device='cuda'); sb=torch.tensor([0.05],device='cuda')\n"
            "ref=torch._scaled_mm(a,b.t(),scale_a=sa,scale_b=sb,out_dtype=torch.float32)\n"
            "torch.cuda.synchronize(); w=time.perf_counter()\n"
            "gr=torch.cuda.CUDAGraph()\n"
            "with torch.cuda.graph(gr): out=torch._scaled_mm(a,b.t(),scale_a=sa,scale_b=sb,out_dtype=torch.float32)\n"
            "cap_ms=(time.perf_counter()-w)*1000\n"
            "gr.replay(); torch.cuda.synchronize()\n"
            "print('CAPTURE_OK', round(cap_ms,3), 'BITWISE', bool(torch.equal(out, ref)), flush=True)\n")
    r = subprocess.run([PY, CAP], capture_output=True, text=True, timeout=600)
    solo = r.stdout.strip()[-160:]
    p1 = subprocess.Popen([PY, CAP], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    p2 = subprocess.Popen([PY, CAP], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    o1, e1 = p1.communicate(timeout=600); o2, e2 = p2.communicate(timeout=600)
    R['s615'] = {'solo': solo, 'concurrent1': o1.strip()[-160:], 'concurrent2': o2.strip()[-160:],
                 'err1': e1.strip()[-120:], 'err2': e2.strip()[-120:]}
    prog(f"615: solo={solo} c1={R['s615']['concurrent1']} c2={R['s615']['concurrent2']}")

# ---------- #643 two-process fairness ----------
if not done('s643'):
    MEAS = os.path.join(ST, 'measurer.py')
    with open(MEAS, 'w') as f:
        f.write(
            "import time, torch\n"
            "E4=torch.float8_e4m3fn\n"
            "g=torch.Generator(device='cuda').manual_seed(4)\n"
            "a=(torch.randn(1024,1024,generator=g,device='cuda')*0.5).to(E4).contiguous()\n"
            "b=(torch.randn(1024,1024,generator=g,device='cuda')*0.5).to(E4).contiguous()\n"
            "sa=torch.tensor([0.05],device='cuda'); sb=torch.tensor([0.05],device='cuda')\n"
            "for _ in range(50): torch._scaled_mm(a,b.t(),scale_a=sa,scale_b=sb,out_dtype=torch.float32)\n"
            "torch.cuda.synchronize(); t0=time.time(); n=0\n"
            "while time.time()-t0 < 6:\n"
            "    torch._scaled_mm(a,b.t(),scale_a=sa,scale_b=sb,out_dtype=torch.float32); n+=1\n"
            "torch.cuda.synchronize(); print('COUNT', n)\n")
    r = subprocess.run([PY, MEAS], capture_output=True, text=True, timeout=300)
    solo = r.stdout.strip()[-80:]
    p1 = subprocess.Popen([PY, MEAS], stdout=subprocess.PIPE, text=True)
    p2 = subprocess.Popen([PY, MEAS], stdout=subprocess.PIPE, text=True)
    o1, _ = p1.communicate(timeout=300); o2, _ = p2.communicate(timeout=300)
    R['s643'] = {'solo': solo, 'conc1': o1.strip()[-80:], 'conc2': o2.strip()[-80:]}
    prog(f"643: {R['s643']}")

# ---------- #648 under profiler / debugger ----------
if not done('s648'):
    res = {}
    recs, r = runj(FB, ['pickidx', 'e4m3', 'TN', 512, 512, 512])
    h = [x for x in recs if x.get('mode') == 'pickidx']
    res['plain_pick'] = h[0].get('pick_index') if h else None
    # rocprofv3
    try:
        od = os.path.join(ST, 'rocprof-out')
        rr = subprocess.run(['rocprofv3', '--stats', '--output-format', 'csv', '--output-directory', od,
                             '--', FB, 'pickidx', 'e4m3', 'TN', '512', '512', '512'],
                            capture_output=True, text=True, timeout=900)
        csvs = []
        for root, dirs, files in os.walk(od):
            for fn in files:
                if fn.endswith('.csv'): csvs.append(os.path.join(root, fn))
        kernel_lines = []
        for c in csvs[:2]:
            txt = open(c, errors='replace').read()
            kernel_lines += [x[:150] for x in txt.splitlines() if 'Cijk' in x][:3]
        res['rocprof'] = {'rc': rr.returncode, 'csvs': [os.path.basename(c) for c in csvs],
                          'kernel_rows': kernel_lines, 'stderr_tail': rr.stderr.strip()[-200:]}
    except Exception as ex:
        res['rocprof'] = {'error': f'{type(ex).__name__}: {ex}'[:200]}
    prog(f"648 rocprof: rc={res.get('rocprof', {}).get('rc')} kernels={res.get('rocprof', {}).get('kernel_rows')}")
    # gdb batch
    try:
        w0 = time.perf_counter()
        rr = subprocess.run(['gdb', '-batch', '-ex', 'run', '-ex', 'bt 2', '--args',
                             FB, 'pickidx', 'e4m3', 'TN', '512', '512', '512'],
                            capture_output=True, text=True, timeout=1200)
        wall = (time.perf_counter() - w0) * 1000
        pj = [x for x in rr.stdout.splitlines() if 'pickidx' in x or 'pick_index' in x]
        res['gdb'] = {'rc': rr.returncode, 'wall_ms': round(wall, 1), 'pick_lines': pj[:2],
                      'stdout_tail': rr.stdout.strip()[-200:]}
    except Exception as ex:
        res['gdb'] = {'error': f'{type(ex).__name__}: {ex}'[:200]}
    prog(f"648 gdb: {res.get('gdb')}")
    R['s648'] = res; prog('s648 done')

prog('state_torch3b COMPLETE')
