#!/usr/bin/env python3
"""FP8-2000 session 7, env_long: #672 repetition trend, #673 passive
DVFS trace, #713/#714 traffic soak. Checkpointed to
~/fp8-2000-run-out/env_long.json."""
import os, sys
VP = os.path.expanduser('~/torch211-venv')
if os.path.realpath(sys.prefix) != os.path.realpath(VP):
    os.execv(os.path.join(VP, 'bin', 'python'), [os.path.join(VP, 'bin', 'python')] + sys.argv)
import json, re, subprocess, time
import torch
t0 = time.time()
OUTD = os.path.expanduser('~/fp8-2000-run-out'); os.makedirs(OUTD, exist_ok=True)
OUT = f'{OUTD}/env_long.json'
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
prog(f'torch {torch.__version__}')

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
def smi():
    out = {}
    try:
        txt = subprocess.run(['rocm-smi', '--showtemp', '--showclocks', '--showpower'],
                             capture_output=True, text=True, timeout=20).stdout
        m = re.search(r'Average Graphics Package Power \(W\): ([\d.]+)', txt)
        if m: out['power_w'] = float(m.group(1))
        for name in ('sclk', 'mclk'):
            m = re.search(r'GPU\[0\]\s*: ' + name + r' clock level: \d+: \((\d+)Mhz\)', txt)
            if m: out[name + '_mhz'] = int(m.group(1))
        m = re.search(r'Temperature \(Sensor junction\) \(C\): ([\d.]+)', txt)
        if m: out['junction_c'] = float(m.group(1))
    except Exception as ex:
        out['smi_error'] = str(ex)[:80]
    return out

# ---------- #672 thousand-run trend ----------
if not done('trend672'):
    a, b, sa, sb = mk(1024, 1024, 1024, seed=7)
    for _ in range(20): smm(a, b, sa, sb)
    torch.cuda.synchronize()
    times = []
    for i in range(1000):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(); smm(a, b, sa, sb); e.record(); torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
        if i % 200 == 199: prog(f'672 run {i + 1}/1000 median-so-far={sorted(times)[len(times)//2]:.4f}')
    # block medians of 100 + linear fit over block index
    blocks = []
    for k in range(10):
        blk = sorted(times[k * 100:(k + 1) * 100]); blocks.append(round(blk[len(blk)//2], 4))
    xs = list(range(10)); xm = sum(xs) / 10; ym = sum(blocks) / 10
    slope = sum((x - xm) * (y - ym) for x, y in zip(xs, blocks)) / sum((x - xm) ** 2 for x in xs)
    R['trend672'] = {'block_medians_ms': blocks, 'slope_ms_per_100runs': round(slope, 5),
                     'first_block_ms': blocks[0], 'last_block_ms': blocks[-1]}
    prog(f"672: {R['trend672']}")

# ---------- #673 passive DVFS: efficiency at the clocks the card picks ----------
if not done('dvfs673'):
    rows = []
    for (M, N, K) in ((256, 256, 256), (512, 512, 512), (1024, 1024, 1024), (2048, 2048, 2048), (2048, 2048, 4096), (4096, 4096, 4096)):
        a, b, sa, sb = mk(M, N, K, seed=8)
        # sustained burst for ~6 s so DVFS settles at this load
        end = time.time() + 6
        n = 0
        while time.time() < end:
            for _ in range(20): smm(a, b, sa, sb)
            n += 20
        torch.cuda.synchronize()
        ms = evtime(lambda: smm(a, b, sa, sb), reps=7)
        s = smi()
        tflops = 2.0 * M * N * K / (ms / 1000) / 1e12
        rows.append({'shape': f'{M}x{N}x{K}', 'ms': round(ms, 4), 'tflops': round(tflops, 1),
                     'smi': s, 'tflops_per_w': round(tflops / s['power_w'], 3) if s.get('power_w') else None})
        prog(f"673 {rows[-1]}")
        del a, b
        torch.cuda.empty_cache()
    R['dvfs673'] = rows; prog('dvfs673 done')

# ---------- #713/#714 varied-traffic soak, then measure ----------
if not done('soak713'):
    import random
    rng = random.Random(11)
    base_a, base_b, base_sa, base_sb = mk(1024, 1024, 1024, seed=9)
    base_ms = evtime(lambda: smm(base_a, base_b, base_sa, base_sb), reps=9)
    base_err_ref = smm(base_a, base_b, base_sa, base_sb); torch.cuda.synchronize()
    stats0 = torch.cuda.memory_stats()
    keep = []
    end = time.time() + 300
    it = 0
    while time.time() < end:
        M = rng.choice([128, 256, 384, 512, 768, 1024, 1536, 2048])
        N = rng.choice([128, 256, 512, 1024, 2048])
        K = rng.choice([256, 512, 1024, 2048, 4096])
        a, b, sa, sb = mk(M, N, K, seed=it)
        o = smm(a, b, sa, sb)
        if it % 3 == 0: keep.append((a, b, o))
        if len(keep) > 40: keep.pop(0)
        if rng.random() < 0.2:
            junk = torch.empty(rng.randint(1, 64) * 1024 * 1024, dtype=torch.uint8, device=dev)
            if rng.random() < 0.5: keep.append((junk,))
        it += 1
        if it % 400 == 0:
            torch.cuda.synchronize()
            st = torch.cuda.memory_stats()
            prog(f"713 it={it} reserved={st.get('reserved_bytes.all.current')} alloc={st.get('allocated_bytes.all.current')}")
    torch.cuda.synchronize()
    stats1 = torch.cuda.memory_stats()
    after_ms = evtime(lambda: smm(base_a, base_b, base_sa, base_sb), reps=9)
    o = smm(base_a, base_b, base_sa, base_sb); torch.cuda.synchronize()
    R['soak713'] = {'iterations': it, 'base_ms_before': base_ms, 'base_ms_after': after_ms,
                    'err_bitwise_after': bool(torch.equal(o, base_err_ref)),
                    'reserved_before': stats0.get('reserved_bytes.all.current'),
                    'reserved_after': stats1.get('reserved_bytes.all.current'),
                    'allocated_after': stats1.get('allocated_bytes.all.current'),
                    'segments_after': stats1.get('segment.all.current')}
    prog(f"713/714: {R['soak713']}")

prog('env_long COMPLETE')
