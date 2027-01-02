#!/usr/bin/env python3
"""FP8-2000 session 7, state_torch2: STATE torch-lane allocator / memory /
profiler / sync-queue labs. Checkpointed to
~/fp8-2000-run-out/state_torch2.json."""
import os, sys
VP = os.path.expanduser('~/torch211-venv')
if os.path.realpath(sys.prefix) != os.path.realpath(VP):
    os.execv(os.path.join(VP, 'bin', 'python'), [os.path.join(VP, 'bin', 'python')] + sys.argv)
import json, time
import torch
t0 = time.time()
OUTD = os.path.expanduser('~/fp8-2000-run-out'); os.makedirs(OUTD, exist_ok=True)
OUT = f'{OUTD}/state_torch2.json'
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
TOTAL = torch.cuda.get_device_properties(0).total_memory
prog(f'torch {torch.__version__} total_mem={TOTAL/2**30:.1f} GiB')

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
def kern_names(fn, reps=3):
    for _ in range(2): fn()
    torch.cuda.synchronize()
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(reps): fn()
            torch.cuda.synchronize()
        out = {}
        for e in prof.key_averages():
            if e.self_device_time_total > 0 and 'Cijk' in e.key:
                out[e.key] = {'count': e.count, 'self_us': e.self_device_time_total}
        return out
    except Exception as ex:
        return {'profiler_error': f'{type(ex).__name__}: {ex}'[:200]}

# ---------- #581 cached vs fresh vs empty_cache ----------
if not done('s581'):
    a, b, sa, sb = mk(1024, 1024, 1024)
    t_cached = evtime(lambda: smm(a, b, sa, sb), reps=7)
    def fresh():
        a2, b2, sa2, sb2 = mk(1024, 1024, 1024, seed=2)
        return smm(a2, b2, sa2, sb2)
    t_fresh = evtime(fresh, reps=7)
    def flushed():
        a2, b2, sa2, sb2 = mk(1024, 1024, 1024, seed=2)
        o = smm(a2, b2, sa2, sb2)
        del a2, b2, o
        torch.cuda.empty_cache()
        return None
    # flushed arm timed by wall (empty_cache forces sync anyway)
    ts = []
    for _ in range(5):
        torch.cuda.synchronize(); w = time.perf_counter(); flushed(); torch.cuda.synchronize()
        ts.append((time.perf_counter() - w) * 1000)
    ts.sort()
    R['s581'] = {'cached_ms': t_cached, 'fresh_alloc_ms': t_fresh, 'empty_cache_cycle_wall_ms': ts[len(ts)//2]}
    prog(f"581: {R['s581']}")

# ---------- #582 fragmentation ----------
if not done('s582'):
    blocks = [torch.empty(8 * 1024 * 1024, dtype=torch.uint8, device=dev) for _ in range(120)]
    for i in range(0, 120, 2): blocks[i] = None
    torch.cuda.synchronize()
    a, b, sa, sb = mk(1024, 1024, 1024, seed=3)
    kn_frag = kern_names(lambda: smm(a, b, sa, sb))
    t_frag = evtime(lambda: smm(a, b, sa, sb), reps=7)
    align = {'a_ptr_mod_512': a.data_ptr() % 512, 'b_ptr_mod_512': b.data_ptr() % 512}
    del blocks, a, b
    torch.cuda.empty_cache()
    a, b, sa, sb = mk(1024, 1024, 1024, seed=3)
    kn_clean = kern_names(lambda: smm(a, b, sa, sb))
    t_clean = evtime(lambda: smm(a, b, sa, sb), reps=7)
    R['s582'] = {'frag_ms': t_frag, 'clean_ms': t_clean, 'frag_kernels': list(kn_frag.keys()),
                 'clean_kernels': list(kn_clean.keys()), 'alignment': align,
                 'a_ptr_mod_512_clean': a.data_ptr() % 512}
    prog(f"582: frag={t_frag:.4f} clean={t_clean:.4f} same_kernel={list(kn_frag.keys()) == list(kn_clean.keys())}")

# ---------- #583 free/realloc rounds ----------
if not done('s583'):
    rows = []
    for r in range(30):
        K = 512 + (r % 5) * 256
        a, b, sa, sb = mk(1024, 1024, K, seed=r)
        t = evtime(lambda: smm(a, b, sa, sb), reps=3, warm=1)
        rows.append({'round': r, 'K': K, 'ms': t, 'a_ptr': a.data_ptr()})
        del a, b
    ptrs = [x['a_ptr'] for x in rows]
    R['s583'] = {'rounds': rows, 'distinct_a_ptrs': len(set(ptrs)),
                 'ms_first5': [round(x['ms'], 4) for x in rows[:5]],
                 'ms_last5': [round(x['ms'], 4) for x in rows[-5:]]}
    prog(f"583: distinct ptrs={len(set(ptrs))}/30 first5={R['s583']['ms_first5']} last5={R['s583']['ms_last5']}")

# ---------- #584 misalignment + allocator rounding ----------
if not done('s584'):
    res = {}
    a, b, sa, sb = mk(512, 512, 512, seed=4)
    ref = smm(a, b, sa, sb); torch.cuda.synchronize()
    flat = b.view(torch.uint8).reshape(-1)
    for off in (0, 1, 2, 4, 8, 16, 256):
        buf = torch.empty(flat.numel() + 512, dtype=torch.uint8, device=dev)
        buf[off:off + flat.numel()] = flat
        bv = buf[off:off + flat.numel()].view(E4).view(512, 512)
        try:
            o = smm(a, bv, sa, sb); torch.cuda.synchronize()
            res[f'off{off}'] = {'ok': True, 'rel': float(((o - ref).norm() / ref.norm()).item()),
                                'ms': evtime(lambda: smm(a, bv, sa, sb), reps=3, warm=1),
                                'ptr_mod': bv.data_ptr() % 512}
        except Exception as ex:
            res[f'off{off}'] = {'ok': False, 'error': f'{type(ex).__name__}: {ex}'[:160], 'ptr_mod': (buf.data_ptr() + off) % 512}
        prog(f"584 off={off}: {res[f'off{off}']}")
    rounding = {}
    for n in (1000, 1023, 1025, 4097, 100000):
        t = torch.empty(n, dtype=torch.uint8, device=dev)
        rounding[f'req{n}'] = t.untyped_storage().nbytes()
        del t
    res['storage_rounding'] = rounding
    R['s584'] = res; prog('s584 done')

# ---------- #599/#600 occupancy ----------
if not done('s599'):
    res = {}
    a, b, sa, sb = mk(1024, 1024, 1024, seed=5)
    base_kn = list(kern_names(lambda: smm(a, b, sa, sb)).keys())
    base_t = evtime(lambda: smm(a, b, sa, sb), reps=7)
    res['occ0'] = {'ms': base_t, 'kernels': base_kn}
    for pct in (50, 80, 85, 90, 95, 98):
        try:
            filler = torch.empty(int(TOTAL * pct / 100), dtype=torch.uint8, device=dev)
            kn = kern_names(lambda: smm(a, b, sa, sb))
            t = evtime(lambda: smm(a, b, sa, sb), reps=5)
            res[f'occ{pct}'] = {'ms': t, 'kernels': list(kn.keys()), 'same_kernel': list(kn.keys()) == base_kn}
            del filler
            torch.cuda.empty_cache()
        except Exception as ex:
            res[f'occ{pct}'] = {'error': f'{type(ex).__name__}: {ex}'[:160]}
            torch.cuda.empty_cache()
        prog(f"599/600 occ{pct}: {res[f'occ{pct}']}")
    R['s599'] = res; prog('s599 done')

# ---------- #602 memory fraction (working set far below) ----------
if not done('s602'):
    res = {}
    a, b, sa, sb = mk(1024, 1024, 1024, seed=6)
    for frac in (0.5, 0.25):
        torch.cuda.set_per_process_memory_fraction(frac, 0)
        kn = list(kern_names(lambda: smm(a, b, sa, sb)).keys())
        t = evtime(lambda: smm(a, b, sa, sb), reps=5)
        res[f'frac{frac}'] = {'ms': t, 'kernels': kn}
        prog(f"602 frac={frac}: {t:.4f} ms")
    torch.cuda.set_per_process_memory_fraction(1.0, 0)
    res['frac1.0'] = {'ms': evtime(lambda: smm(a, b, sa, sb), reps=5),
                      'kernels': list(kern_names(lambda: smm(a, b, sa, sb)).keys())}
    R['s602'] = res; prog('s602 done')

# ---------- #641 cap nearly exhausted ----------
if not done('s641'):
    res = {}
    torch.cuda.empty_cache()
    torch.cuda.set_per_process_memory_fraction(0.03, 0)
    try:
        a, b, sa, sb = mk(1024, 1024, 1024, seed=7)
        chunks = []
        try:
            for _ in range(64):
                chunks.append(torch.empty(16 * 1024 * 1024, dtype=torch.uint8, device=dev))
        except torch.OutOfMemoryError:
            pass
        res['filler_chunks_16MB'] = len(chunks)
        filler = chunks
        try:
            o = smm(a, b, sa, sb); torch.cuda.synchronize()
            res['outcome'] = 'ran'
            res['kernels'] = list(kern_names(lambda: smm(a, b, sa, sb)).keys())
            res['ms'] = evtime(lambda: smm(a, b, sa, sb), reps=3, warm=1)
        except Exception as ex:
            res['outcome'] = 'failed'; res['error'] = f'{type(ex).__name__}: {ex}'[:200]
        del filler, a, b
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0, 0)
        torch.cuda.empty_cache()
    prog(f"641: {res}")
    R['s641'] = res; prog('s641 done')

# ---------- #630/#631 cache across shape switches ----------
if not done('s630'):
    A = mk(512, 512, 512, seed=8); B = mk(2048, 2048, 1024, seed=9)
    def seq(flush):
        tot = 0.0
        for r in range(6):
            for (a, b, sa, sb) in (A, B, A):
                if flush: torch.cuda.empty_cache()
                tot += evtime(lambda: smm(a, b, sa, sb), reps=1, warm=0)
        return tot
    keep = seq(False); flushed = seq(True)
    shapes = [mk(256 * (i + 1), 512, 512, seed=20 + i) for i in range(8)]
    def mixed(flush):
        tot = 0.0
        for r in range(10):
            for (a, b, sa, sb) in shapes:
                if flush: torch.cuda.empty_cache()
                tot += evtime(lambda: smm(a, b, sa, sb), reps=1, warm=0)
        return tot
    R['s630'] = {'ABA_keep_total_ms': keep, 'ABA_flush_total_ms': flushed,
                 'mixed_keep_total_ms': mixed(False), 'mixed_flush_total_ms': mixed(True)}
    prog(f"630/631: {R['s630']}")

# ---------- #632 small GEMM after big churn ----------
if not done('s632'):
    a, b, sa, sb = mk(512, 512, 512, seed=10)
    before = evtime(lambda: smm(a, b, sa, sb), reps=9)
    bigs = [torch.empty(1024 * 1024 * 1024, dtype=torch.uint8, device=dev) for _ in range(4)]
    del bigs
    after = evtime(lambda: smm(a, b, sa, sb), reps=9)
    st = torch.cuda.memory_stats()
    R['s632'] = {'before_ms': before, 'after_churn_ms': after,
                 'segments': st.get('segment.all.current'), 'reserved_bytes': st.get('reserved_bytes.all.current')}
    prog(f"632: {R['s632']}")

# ---------- #633 memory pool isolation ----------
if not done('s633'):
    res = {}
    try:
        pool = torch.cuda.MemPool()
        a, b, sa, sb = mk(512, 512, 512, seed=11)
        ref = smm(a, b, sa, sb); torch.cuda.synchronize()
        with torch.cuda.use_mem_pool(pool):
            a2, b2, sa2, sb2 = mk(512, 512, 512, seed=11)
            o2 = smm(a2, b2, sa2, sb2)
        torch.cuda.synchronize()
        res['pool_ok'] = True
        res['pool_bitwise'] = bool(torch.equal(o2, ref))
        ts_pool, ts_def = [], []
        for r in range(50):
            junk = [torch.empty(4 * 1024 * 1024, dtype=torch.uint8, device=dev) for _ in range(r % 7)]
            with torch.cuda.use_mem_pool(pool):
                t = evtime(lambda: smm(a2, b2, sa2, sb2), reps=1, warm=0)
            ts_pool.append(t)
            t = evtime(lambda: smm(a, b, sa, sb), reps=1, warm=0)
            ts_def.append(t)
            del junk
        import statistics as st_
        res['pool_ms_mean'] = st_.mean(ts_pool); res['pool_ms_stdev'] = st_.stdev(ts_pool)
        res['def_ms_mean'] = st_.mean(ts_def); res['def_ms_stdev'] = st_.stdev(ts_def)
    except Exception as ex:
        res['pool_ok'] = False; res['error'] = f'{type(ex).__name__}: {ex}'[:250]
    prog(f"633: {res}")
    R['s633'] = res; prog('s633 done')

# ---------- #640 torch arm: errored call leaves state? ----------
if not done('s640t'):
    a, b, sa, sb = mk(512, 512, 512, seed=12)
    ref = smm(a, b, sa, sb); torch.cuda.synchronize()
    t_good1 = evtime(lambda: smm(a, b, sa, sb), reps=7)
    bad_sa = torch.tensor([0.05, 0.05], device=dev)
    err = None
    try:
        torch._scaled_mm(a, b.t(), scale_a=bad_sa, scale_b=sb, out_dtype=torch.float32)
        torch.cuda.synchronize()
    except Exception as ex:
        err = f'{type(ex).__name__}: {ex}'[:150]
    o = smm(a, b, sa, sb); torch.cuda.synchronize()
    t_good2 = evtime(lambda: smm(a, b, sa, sb), reps=7)
    R['s640t'] = {'error_raised': err, 'post_error_bitwise': bool(torch.equal(o, ref)),
                  't_before_ms': t_good1, 't_after_ms': t_good2,
                  'kernels_after': list(kern_names(lambda: smm(a, b, sa, sb)).keys())}
    prog(f"640t: {R['s640t']}")

# ---------- #646 profiler on/off ----------
if not done('s646'):
    a, b, sa, sb = mk(1024, 1024, 1024, seed=13)
    t_off = evtime(lambda: smm(a, b, sa, sb), reps=9)
    kn = kern_names(lambda: smm(a, b, sa, sb), reps=9)
    tot_us = sum(v['self_us'] for v in kn.values() if isinstance(v, dict))
    cnt = sum(v['count'] for v in kn.values() if isinstance(v, dict))
    R['s646'] = {'t_profiler_off_ms': t_off, 'kernels': list(kn.keys()),
                 'profiler_self_us_per_call': (tot_us / cnt) if cnt else None}
    prog(f"646: off={t_off:.4f} kernels={len(kn)}")

# ---------- #647 memory-history recording on/off ----------
if not done('s647'):
    a, b, sa, sb = mk(512, 512, 512, seed=14)
    def loop200():
        for _ in range(200): smm(a, b, sa, sb)
        torch.cuda.synchronize()
    w0 = time.perf_counter(); loop200(); t_off = (time.perf_counter() - w0) * 1000
    res = {'off_200calls_ms': t_off}
    try:
        torch.cuda.memory._record_memory_history(True)
        w0 = time.perf_counter(); loop200(); t_on = (time.perf_counter() - w0) * 1000
        torch.cuda.memory._record_memory_history(False)
        res['on_200calls_ms'] = t_on; res['api_ok'] = True
    except Exception as ex:
        res['api_ok'] = False; res['error'] = f'{type(ex).__name__}: {ex}'[:200]
    prog(f"647: {res}")
    R['s647'] = res; prog('s647 done')

# ---------- #619/#620 sync patterns ----------
if not done('s619'):
    a, b, sa, sb = mk(512, 512, 512, seed=15)
    def burst(nosync):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(100):
            smm(a, b, sa, sb)
            if not nosync: torch.cuda.synchronize()
        e.record(); torch.cuda.synchronize()
        return s.elapsed_time(e)
    tb = [burst(True) for _ in range(3)]; ts_ = [burst(False) for _ in range(3)]
    # next-call latency after stream-sync vs device-sync
    lat = {}
    for mode in ('stream', 'device'):
        vals = []
        st = torch.cuda.Stream()
        for _ in range(7):
            with torch.cuda.stream(st):
                for _ in range(20): smm(a, b, sa, sb)
            if mode == 'stream': st.synchronize()
            else: torch.cuda.synchronize()
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(st):
                e0.record(); smm(a, b, sa, sb); e1.record()
            torch.cuda.synchronize()
            vals.append(e0.elapsed_time(e1))
        vals.sort(); lat[mode] = vals[len(vals)//2]
    R['s619'] = {'backtoback_100_ms': min(tb), 'sync_each_100_ms': min(ts_), 'next_call_latency_ms': lat}
    prog(f"619/620: {R['s619']}")

# ---------- #621 launch-ahead depth ----------
if not done('s621'):
    a, b, sa, sb = mk(128, 128, 128, seed=16)
    ref = smm(a, b, sa, sb); torch.cuda.synchronize()
    res = {}
    for depth in (10, 100, 1000, 10000, 50000):
        try:
            torch.cuda.synchronize(); w0 = time.perf_counter()
            last = None
            for _ in range(depth): last = smm(a, b, sa, sb)
            launch_ms = (time.perf_counter() - w0) * 1000
            torch.cuda.synchronize()
            res[f'd{depth}'] = {'enqueue_wall_ms': launch_ms, 'per_call_us': launch_ms * 1000 / depth,
                                'final_bitwise': bool(torch.equal(last, ref))}
        except Exception as ex:
            res[f'd{depth}'] = {'error': f'{type(ex).__name__}: {ex}'[:150]}
            torch.cuda.synchronize()
        prog(f"621 d={depth}: {res[f'd{depth}']}")
    R['s621'] = res; prog('s621 done')

# ---------- #622 pick into empty vs deep queue ----------
if not done('s622'):
    a, b, sa, sb = mk(128, 128, 128, seed=17)
    at, bt, sat, sbt = mk(1024, 1024, 1024, seed=18)
    kn_empty = kern_names(lambda: smm(at, bt, sat, sbt))
    def deep():
        for _ in range(2000): smm(a, b, sa, sb)
        smm(at, bt, sat, sbt)
    kn_deep_all = kern_names(deep, reps=1)
    tgt = [k for k in kn_deep_all if 'MT128' in k or 'MT256' in k]
    R['s622'] = {'empty_queue_kernels': list(kn_empty.keys()), 'deep_queue_target_kernels': tgt}
    prog(f"622: empty={list(kn_empty.keys())} deep_target={tgt}")

# ---------- #645 accumulation drift: reused vs fresh output ----------
if not done('s645'):
    res = {}
    a, b, sa, sb = mk(512, 512, 512, seed=19)
    # sub-arm 1: out= reuse if supported
    try:
        buf = torch.empty(512, 512, dtype=torch.float32, device=dev)
        outs = []
        for r in range(50):
            torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32, out=buf)
            if r in (0, 25, 49): outs.append(buf.clone())
        torch.cuda.synchronize()
        res['out_reuse_supported'] = True
        res['out_reuse_stable'] = bool(torch.equal(outs[0], outs[1]) and torch.equal(outs[1], outs[2]))
    except Exception as ex:
        res['out_reuse_supported'] = False; res['out_error'] = f'{type(ex).__name__}: {ex}'[:150]
    # sub-arm 2: chained rounds, reused accumulator buffer vs fresh tensors
    def chain(reuse):
        x = (torch.randn(512, 512, generator=torch.Generator(device=dev).manual_seed(3), device=dev) * 0.5).to(E4).contiguous()
        acc = torch.zeros(512, 512, dtype=torch.float32, device=dev)
        for r in range(100):
            o = smm(x, b, sa, sb)
            if reuse: acc.add_(o)
            else: acc = acc + o
            x = (acc * 0.01).to(E4).contiguous()
        return acc
    acc_r = chain(True); acc_f = chain(False)
    res['chain_bitwise'] = bool(torch.equal(acc_r, acc_f))
    res['chain_rel'] = float(((acc_r - acc_f).norm() / acc_f.norm()).item())
    prog(f"645: {res}")
    R['s645'] = res; prog('s645 done')

prog('state_torch2 COMPLETE')
