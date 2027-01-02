#!/usr/bin/env python3
"""FP8-2000 session 7, env_cold: ENV cold/warmth-transfer arms.
Checkpointed to ~/fp8-2000-run-out/env_cold.json."""
import os, sys
VP = os.path.expanduser('~/torch211-venv')
if os.path.realpath(sys.prefix) != os.path.realpath(VP):
    os.execv(os.path.join(VP, 'bin', 'python'), [os.path.join(VP, 'bin', 'python')] + sys.argv)
import json, subprocess, time
import torch
t0 = time.time()
OUTD = os.path.expanduser('~/fp8-2000-run-out'); os.makedirs(OUTD, exist_ok=True)
OUT = f'{OUTD}/env_cold.json'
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
PY = os.path.join(VP, 'bin', 'python')
SB = '~/fp8-state/statebench'
ST = os.path.expanduser('~/fp8-state'); os.makedirs(ST, exist_ok=True)
prog(f'torch {torch.__version__}')

# ---------- recon: llama binaries ----------
if not done('recon'):
    bins = []
    bd = os.path.expanduser('~/wave4-llama/build/bin')
    if os.path.isdir(bd): bins = sorted(os.listdir(bd))
    R['recon'] = {'llama_bin_dir': bins,
                  'glimmer_gguf_exists': os.path.exists('/mnt/nvme-stage/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF/Particle-Muse-Glimmer-1.5-30B-Q3_K_M.gguf')}
    prog(f"recon: server={'llama-server' in bins} cli={'llama-cli' in bins} gguf={R['recon']['glimmer_gguf_exists']}")

def sub(script, timeout=600):
    p = os.path.join(ST, 'env_sub.py')
    with open(p, 'w') as f: f.write(script)
    r = subprocess.run([PY, p], capture_output=True, text=True, timeout=timeout)
    lines = [x for x in r.stdout.splitlines() if x.startswith('RESULT')]
    return lines[0] if lines else f'rc={r.returncode} out={r.stdout[-200:]} err={r.stderr[-200:]}'

BASE = (
    "import time, torch\n"
    "E4=torch.float8_e4m3fn\n"
    "def mk(M,N,K,seed=1):\n"
    "    g=torch.Generator(device='cuda').manual_seed(seed)\n"
    "    a=(torch.randn(M,K,generator=g,device='cuda')*0.5).to(E4).contiguous()\n"
    "    b=(torch.randn(N,K,generator=g,device='cuda')*0.5).to(E4).contiguous()\n"
    "    return a,b,torch.tensor([0.05],device='cuda'),torch.tensor([0.05],device='cuda')\n"
    "def smm(a,b,sa,sb): return torch._scaled_mm(a,b.t(),scale_a=sa,scale_b=sb,out_dtype=torch.float32)\n"
    "def first(a,b,sa,sb):\n"
    "    s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)\n"
    "    torch.cuda.synchronize(); w=time.perf_counter(); s.record(); o=smm(a,b,sa,sb); e.record(); torch.cuda.synchronize()\n"
    "    return s.elapsed_time(e), (time.perf_counter()-w)*1000\n"
    "def steady(a,b,sa,sb):\n"
    "    ts=[]\n"
    "    for i in range(7):\n"
    "        s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)\n"
    "        s.record(); smm(a,b,sa,sb); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))\n"
    "    ts.sort(); return ts[len(ts)//2]\n"
)

# ---------- #675/#707 elementwise pre-warm, then first FP8 ----------
if not done('l2warm'):
    script = BASE + (
        "a,b,sa,sb = mk(512,512,512)\n"
        "big = torch.randn(64*1024*1024, device='cuda')\n"
        "for _ in range(30): big.mul_(1.0001)\n"
        "torch.cuda.synchronize()\n"
        "f_ev, f_wall = first(a,b,sa,sb)\n"
        "print('RESULT', {'arm':'elementwise_first','first_event_ms':round(f_ev,3),'first_wall_ms':round(f_wall,3),'steady_ms':round(steady(a,b,sa,sb),4)})\n")
    R['l2warm'] = sub(script); prog(f"675/707: {R['l2warm']}")

# ---------- #689 BF16 warm-up first, then FP8 ----------
if not done('bf16warm'):
    script = BASE + (
        "a,b,sa,sb = mk(512,512,512)\n"
        "x = torch.randn(2048,2048, device='cuda', dtype=torch.bfloat16)\n"
        "w = torch.randn(2048,2048, device='cuda', dtype=torch.bfloat16)\n"
        "for _ in range(20): x @ w\n"
        "torch.cuda.synchronize()\n"
        "f_ev, f_wall = first(a,b,sa,sb)\n"
        "print('RESULT', {'arm':'bf16_first','first_event_ms':round(f_ev,3),'first_wall_ms':round(f_wall,3),'steady_ms':round(steady(a,b,sa,sb),4)})\n")
    R['bf16warm'] = sub(script); prog(f"689: {R['bf16warm']}")

# ---------- #712 cross-lane warmth ----------
TRITON_PART = (
    "import triton, triton.language as tl\n"
    "@triton.jit\n"
    "def gk(pa, pb, pc, M, N, K, sam, sak, sbn, sbk, scm, scn, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):\n"
    "    pm = tl.program_id(0); pn = tl.program_id(1)\n"
    "    rm = pm*BM + tl.arange(0, BM); rn = pn*BN + tl.arange(0, BN); rk = tl.arange(0, BK)\n"
    "    acc = tl.zeros((BM, BN), dtype=tl.float32)\n"
    "    for kk in range(0, K, BK):\n"
    "        av = tl.load(pa + rm[:, None]*sam + (kk+rk)[None, :]*sak)\n"
    "        bv = tl.load(pb + rn[None, :]*sbn + (kk+rk)[:, None]*sbk)\n"
    "        acc += tl.dot(av, bv)\n"
    "    tl.store(pc + rm[:, None]*scm + rn[None, :]*scn, acc)\n"
    "def tgemm(a, b, out):\n"
    "    gk[(8,8)](a, b, out, 512, 512, 512, a.stride(0), a.stride(1), b.stride(0), b.stride(1), out.stride(0), out.stride(1), BM=64, BN=64, BK=64)\n"
    "    return out\n"
)
if not done('x712a'):
    script = BASE + TRITON_PART + (
        "a,b,sa,sb = mk(512,512,512)\n"
        "out = torch.empty(512,512, device='cuda', dtype=torch.float32)\n"
        "for _ in range(3): tgemm(a, b, out)\n"
        "torch.cuda.synchronize()\n"
        "f_ev, f_wall = first(a,b,sa,sb)\n"
        "print('RESULT', {'arm':'triton_then_torch','torch_first_event_ms':round(f_ev,3),'torch_steady_ms':round(steady(a,b,sa,sb),4)})\n")
    R['x712a'] = sub(script); prog(f"712a: {R['x712a']}")
if not done('x712b'):
    script = BASE + TRITON_PART + (
        "a,b,sa,sb = mk(512,512,512)\n"
        "for _ in range(5): smm(a,b,sa,sb)\n"
        "torch.cuda.synchronize()\n"
        "out = torch.empty(512,512, device='cuda', dtype=torch.float32)\n"
        "torch.cuda.synchronize(); w=time.perf_counter(); tgemm(a, b, out); torch.cuda.synchronize()\n"
        "print('RESULT', {'arm':'torch_then_triton','triton_first_wall_ms':round((time.perf_counter()-w)*1000,3)})\n")
    R['x712b'] = sub(script); prog(f"712b: {R['x712b']}")

# ---------- #659/#691 process A exits, process B starts ----------
if not done('exits'):
    scriptA = BASE + (
        "a,b,sa,sb = mk(512,512,512)\n"
        "for _ in range(20): smm(a,b,sa,sb)\n"
        "torch.cuda.synchronize(); print('RESULT A_DONE', flush=True)\n")
    p = os.path.join(ST, 'env_subA.py')
    with open(p, 'w') as f: f.write(scriptA)
    rA = subprocess.run([PY, p], capture_output=True, text=True, timeout=600)
    scriptB = BASE + (
        "a,b,sa,sb = mk(512,512,512)\n"
        "f_ev, f_wall = first(a,b,sa,sb)\n"
        "print('RESULT', {'arm':'B_after_A_exit','first_event_ms':round(f_ev,3),'steady_ms':round(steady(a,b,sa,sb),4)})\n")
    R['exits'] = {'A_rc': rA.returncode, 'B': sub(scriptB)}
    prog(f"659/691: {R['exits']}")

# ---------- #680 cold-call output vs warm output ----------
if not done('coldbit'):
    script = BASE + (
        "a,b,sa,sb = mk(512,512,512)\n"
        "s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)\n"
        "s.record(); o1 = smm(a,b,sa,sb); e.record(); torch.cuda.synchronize()\n"
        "cold_ms = s.elapsed_time(e); o1c = o1.clone()\n"
        "for _ in range(20): o2 = smm(a,b,sa,sb)\n"
        "torch.cuda.synchronize()\n"
        "print('RESULT', {'cold_first_ms':round(cold_ms,3),'bitwise_cold_vs_warm':bool(torch.equal(o1c, o2)),'steady_ms':round(steady(a,b,sa,sb),4)})\n")
    R['coldbit'] = sub(script); prog(f"680: {R['coldbit']}")

# ---------- bf16 firstpick pair (#676/#688) ----------
if not done('firstpick_pair'):
    res = {}
    for fmt in ('bf16', 'e4m3'):
        r = subprocess.run([SB, 'firstpick', fmt, 'TN', '512', '512', '512'], capture_output=True, text=True, timeout=600)
        for line in r.stdout.splitlines():
            if line.strip().startswith('{') and 'firstpick' in line: res[fmt] = line.strip()
    R['firstpick_pair'] = res; prog(f"676/688: {res}")

def mk(M, N, K, seed=1):
    g = torch.Generator(device=dev).manual_seed(seed)
    a = (torch.randn(M, K, generator=g, device=dev) * 0.5).to(E4).contiguous()
    b = (torch.randn(N, K, generator=g, device=dev) * 0.5).to(E4).contiguous()
    return a, b, torch.tensor([0.05], device=dev), torch.tensor([0.05], device=dev)
def smm(a, b, sa, sb):
    return torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32)
def single(fn):
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    s.record(); r = fn(); e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e), r

# ---------- #722 concurrent first calls across streams ----------
if not done('conc_first'):
    shapes = [(384 + 64 * i, 512, 512) for i in range(8)]
    parts = [mk(*s, seed=200 + i) for i, s in enumerate(shapes)]
    # sequential firsts
    seq = []
    parts2 = [mk(*s, seed=300 + i) for i, s in enumerate(shapes)]
    w0 = time.perf_counter()
    for (a, b, sa, sb) in parts2: smm(a, b, sa, sb)
    torch.cuda.synchronize(); seq_wall = (time.perf_counter() - w0) * 1000
    streams = [torch.cuda.Stream() for _ in range(8)]
    w0 = time.perf_counter()
    for (a, b, sa, sb), st in zip(parts, streams):
        with torch.cuda.stream(st): smm(a, b, sa, sb)
    torch.cuda.synchronize(); conc_wall = (time.perf_counter() - w0) * 1000
    R['conc_first'] = {'sequential_firsts_wall_ms': round(seq_wall, 3), 'concurrent_firsts_wall_ms': round(conc_wall, 3)}
    prog(f"722: {R['conc_first']}")

# ---------- #657 spaced calls to 95% ----------
if not done('spaced95'):
    a, b, sa, sb = mk(448, 448, 448, seed=55)
    steady_target = None
    series = []
    w0 = time.perf_counter()
    for i in range(12):
        t, _ = single(lambda: smm(a, b, sa, sb))
        series.append(round(t, 4))
        if i >= 2: time.sleep(1.0)
    wall = time.perf_counter() - w0
    tail = sorted(series[-4:]); steady_est = tail[len(tail)//2]
    thresh = steady_est / 0.95
    n95 = next((i + 1 for i, t in enumerate(series) if t <= thresh), None)
    R['spaced95'] = {'series_ms': series, 'calls_to_95pct': n95, 'wall_s': round(wall, 2), 'steady_est_ms': steady_est}
    prog(f"657: {R['spaced95']}")

# ---------- #690 extended idle gaps ----------
if not done('gaps_ext'):
    a, b, sa, sb = mk(512, 512, 512, seed=66)
    base = None
    ts = []
    for _ in range(7):
        t, _ = single(lambda: smm(a, b, sa, sb)); ts.append(t)
    ts.sort(); base = ts[len(ts)//2]
    res = {'steady_ms': round(base, 4)}
    for gap in (120, 300):
        end = time.time() + gap
        while time.time() < end:
            prog(f'690 gap {gap}s ({max(0, end - time.time()):.0f}s left)')
            time.sleep(min(10, max(0.1, end - time.time())))
        t, _ = single(lambda: smm(a, b, sa, sb))
        res[f'gap{gap}_first_ms'] = round(t, 4)
        prog(f"690 gap={gap}: first={t:.4f}")
    R['gaps_ext'] = res; prog('gaps_ext done')

# ---------- #660 idle then bitwise ----------
if not done('idlebit'):
    a, b, sa, sb = mk(512, 512, 512, seed=67)
    ref = smm(a, b, sa, sb); torch.cuda.synchronize()
    end = time.time() + 45
    while time.time() < end:
        prog(f'660 idle ({max(0, end - time.time()):.0f}s left)')
        time.sleep(min(10, max(0.1, end - time.time())))
    t, o = single(lambda: smm(a, b, sa, sb))
    R['idlebit'] = {'idle_s': 45, 'first_after_ms': round(t, 4), 'bitwise_vs_warm_ref': bool(torch.equal(o, ref))}
    prog(f"660: {R['idlebit']}")

# ---------- #723 burst cycles ----------
if not done('burst'):
    a, b, sa, sb = mk(512, 512, 512, seed=68)
    cyc = []
    for c in range(3):
        for _ in range(20): smm(a, b, sa, sb)
        torch.cuda.synchronize()
        end = time.time() + 60
        while time.time() < end:
            prog(f'723 cycle {c} idle ({max(0, end - time.time()):.0f}s left)')
            time.sleep(min(10, max(0.1, end - time.time())))
        t, _ = single(lambda: smm(a, b, sa, sb))
        cyc.append(round(t, 4))
        prog(f"723 cycle {c}: first after 60s idle = {t:.4f}")
    R['burst'] = {'first_after_gap_per_cycle_ms': cyc}
    prog('burst done')

prog('env_cold COMPLETE')
