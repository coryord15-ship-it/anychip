#!/usr/bin/env python3
"""FP8-2000 session 7, state_torch1: STATE torch-lane labs - streams,
priorities, events, batched/grouped, HIP graphs (torch), preemption.
Checkpointed to ~/fp8-2000-run-out/state_torch1.json."""
import os, sys
VP = os.path.expanduser('~/torch211-venv')
if os.path.realpath(sys.prefix) != os.path.realpath(VP):
    os.execv(os.path.join(VP, 'bin', 'python'), [os.path.join(VP, 'bin', 'python')] + sys.argv)
import json, time, ctypes
import torch
t0 = time.time()
OUTD = os.path.expanduser('~/fp8-2000-run-out'); os.makedirs(OUTD, exist_ok=True)
OUT = f'{OUTD}/state_torch1.json'
R = {}
if os.path.exists(OUT):
    try: R = json.load(open(OUT))
    except Exception: R = {}
def prog(m):
    print(f'[{time.time()-t0:7.1f}s] {m}', flush=True)
    try: json.dump(R, open(OUT, 'w'), indent=1)
    except Exception: pass
def done(k): return k in R
dev = 'cuda'
E4 = torch.float8_e4m3fn
torch.manual_seed(7)
prog(f'torch {torch.__version__} dev={torch.cuda.get_device_name(0)}')

def mk(M, N, K, seed=1):
    g = torch.Generator(device=dev).manual_seed(seed)
    a = (torch.randn(M, K, generator=g, device=dev) * 0.5).to(E4).contiguous()
    b = (torch.randn(N, K, generator=g, device=dev) * 0.5).to(E4).contiguous()
    sa = torch.tensor([0.05], device=dev); sb = torch.tensor([0.05], device=dev)
    return a, b, sa, sb
def smm(a, b, sa, sb):
    return torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32)
def evtime(fn, reps=5, warm=2):
    ts = []
    for i in range(warm + reps):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        if i >= warm: ts.append(s.elapsed_time(e))
    ts.sort(); return ts[len(ts)//2]
def walltime(fn, reps=5, warm=2):
    ts = []
    for i in range(warm + reps):
        torch.cuda.synchronize(); w = time.perf_counter(); fn(); torch.cuda.synchronize()
        if i >= warm: ts.append((time.perf_counter() - w) * 1000)
    ts.sort(); return ts[len(ts)//2]
def kern_names(fn, reps=3):
    for _ in range(2): fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(reps): fn()
        torch.cuda.synchronize()
    out = {}
    for e in prof.key_averages():
        if e.self_device_time_total > 0: out[e.key] = {'count': e.count, 'self_us': e.self_device_time_total}
    return out

# ---------- batched probe + #556 grouped ----------
if not done('batched'):
    res = {}
    try:
        B, M, N, K = 4, 256, 256, 512
        g = torch.Generator(device=dev).manual_seed(3)
        A = (torch.randn(B, M, K, generator=g, device=dev) * 0.5).to(E4).contiguous()
        Bm = (torch.randn(B, N, K, generator=g, device=dev) * 0.5).to(E4).contiguous()
        sa = torch.tensor([0.05], device=dev); sb = torch.tensor([0.05], device=dev)
        out = torch._scaled_mm(A, Bm.transpose(1, 2), scale_a=sa, scale_b=sb, out_dtype=torch.float32)
        ref = torch.stack([smm(A[i], Bm[i], sa, sb) for i in range(B)])
        res['batched_ok'] = True
        res['batched_rel_vs_loop'] = float(((out - ref).norm() / ref.norm()).item())
        tb = walltime(lambda: torch._scaled_mm(A, Bm.transpose(1, 2), scale_a=sa, scale_b=sb, out_dtype=torch.float32))
        tl = walltime(lambda: [smm(A[i], Bm[i], sa, sb) for i in range(B)])
        res['batched_ms'] = tb; res['loop_ms'] = tl
    except Exception as ex:
        res['batched_ok'] = False; res['error'] = f'{type(ex).__name__}: {ex}'[:300]
    prog(f"batched: {res}")
    # grouped: mixed shapes, same K
    try:
        shapes = [(256, 512, 1024), (512, 256, 1024), (128, 768, 1024)]
        parts = [mk(M, N, K, seed=10 + i) for i, (M, N, K) in enumerate(shapes)]
        t_sep = walltime(lambda: [smm(a, b, sa, sb) for a, b, sa, sb in parts])
        Mp = max(s[0] for s in shapes); Np = max(s[1] for s in shapes); K = 1024; B = len(shapes)
        Ap = torch.zeros(B, Mp, K, dtype=E4, device=dev); Bp = torch.zeros(B, Np, K, dtype=E4, device=dev)
        sa = torch.tensor([0.05], device=dev); sb = torch.tensor([0.05], device=dev)
        for i, (a, b, _, _) in enumerate(parts):
            Ap[i, :a.shape[0], :] = a; Bp[i, :b.shape[0], :] = b
        gout = torch._scaled_mm(Ap, Bp.transpose(1, 2), scale_a=sa, scale_b=sb, out_dtype=torch.float32)
        t_grp = walltime(lambda: torch._scaled_mm(Ap, Bp.transpose(1, 2), scale_a=sa, scale_b=sb, out_dtype=torch.float32))
        errs = []
        for i, (a, b, sa1, sb1) in enumerate(parts):
            M, N, _ = shapes[i]
            ref = smm(a, b, sa1, sb1)
            errs.append(float(((gout[i, :M, :N] - ref).norm() / ref.norm()).item()))
        res['grouped_ok'] = True; res['grouped_sep_ms'] = t_sep; res['grouped_padded_ms'] = t_grp
        res['grouped_block_rel'] = errs
        res['grouped_flop_waste'] = float(sum(Mp * Np for _ in shapes) / sum(M * N for M, N, _ in shapes))
    except Exception as ex:
        res['grouped_ok'] = False; res['grouped_error'] = f'{type(ex).__name__}: {ex}'[:300]
    prog(f"grouped: {res.get('grouped_ok')} sep={res.get('grouped_sep_ms')} grp={res.get('grouped_padded_ms')}")
    R['batched'] = res; prog('batched done')

# ---------- #567 two streams ----------
if not done('s567'):
    a, b, sa, sb = mk(2048, 2048, 4096)
    solo = evtime(lambda: smm(a, b, sa, sb))
    def two():
        s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
        with torch.cuda.stream(s1): smm(a, b, sa, sb)
        with torch.cuda.stream(s2): smm(a, b, sa, sb)
    conc = walltime(two)
    R['s567'] = {'solo_ms': solo, 'two_stream_wall_ms': conc, 'sum_solo_ms': 2 * solo,
                 'overlap_gain': 2 * solo / conc}
    prog(f"567: {R['s567']}")

# ---------- #568 throughput vs stream count ----------
if not done('s568'):
    a, b, sa, sb = mk(512, 512, 512)
    res = {}
    for S in (1, 2, 4, 8):
        streams = [torch.cuda.Stream() for _ in range(S)]
        def run(streams=streams):
            for i in range(64):
                with torch.cuda.stream(streams[i % len(streams)]): smm(a, b, sa, sb)
        w = walltime(run, reps=3, warm=1)
        res[f'S{S}'] = {'wall_ms': w, 'gemm_per_s': 64 / (w / 1000)}
        prog(f"568 S={S}: {res[f'S{S}']}")
    R['s568'] = res; prog('s568 done')

# ---------- #569 starvation ----------
if not done('s569'):
    al, bl, sal, sbl = mk(512, 512, 32768, seed=5)
    as_, bs, sas, sbs = mk(512, 512, 512, seed=6)
    solo_long = evtime(lambda: smm(al, bl, sal, sbl))
    solo_small = evtime(lambda: smm(as_, bs, sas, sbs))
    def starved():
        sA, sB = torch.cuda.Stream(), torch.cuda.Stream()
        evA = torch.cuda.Event(enable_timing=True); evB = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(sA):
            for _ in range(4): smm(al, bl, sal, sbl)
        evA.record(sB)  # marker only; real timing below via wall
        w0 = time.perf_counter()
        with torch.cuda.stream(sB):
            st = torch.cuda.Event(enable_timing=True); en = torch.cuda.Event(enable_timing=True)
            st.record(); smm(as_, bs, sas, sbs); en.record()
        torch.cuda.synchronize()
        return (time.perf_counter() - w0) * 1000, st.elapsed_time(en)
    lat = []
    for _ in range(3):
        w, kern = starved(); lat.append({'small_wall_latency_ms': w, 'small_kernel_ms': kern})
    R['s569'] = {'solo_long_ms': solo_long, 'solo_small_ms': solo_small, 'under_load': lat}
    prog(f"569: {R['s569']}")

# ---------- #570 concurrent correctness ----------
if not done('s570'):
    a1, b1, sa1, sb1 = mk(1024, 1024, 1024, seed=11)
    a2, b2, sa2, sb2 = mk(1024, 1024, 1024, seed=12)
    ref1, ref2 = smm(a1, b1, sa1, sb1), smm(a2, b2, sa2, sb2)
    torch.cuda.synchronize()
    bad = 0; maxrel = 0.0
    for r in range(20):
        s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
        with torch.cuda.stream(s1): o1 = smm(a1, b1, sa1, sb1)
        with torch.cuda.stream(s2): o2 = smm(a2, b2, sa2, sb2)
        torch.cuda.synchronize()
        if not torch.equal(o1, ref1) or not torch.equal(o2, ref2): bad += 1
        maxrel = max(maxrel, float(((o1 - ref1).norm() / ref1.norm()).item()),
                     float(((o2 - ref2).norm() / ref2.norm()).item()))
    R['s570'] = {'rounds': 20, 'mismatch_rounds': bad, 'max_rel': maxrel}
    prog(f"570: {R['s570']}")

# ---------- #571 stream priorities ----------
if not done('s571'):
    res = {}
    try:
        hip = ctypes.CDLL('libamdhip64.so')
        least = ctypes.c_int(0); greatest = ctypes.c_int(0)
        rc = hip.hipDeviceGetStreamPriorityRange(ctypes.byref(least), ctypes.byref(greatest))
        res['priority_range'] = {'rc': rc, 'least_priority': least.value, 'greatest_priority': greatest.value}
        shi = torch.cuda.Stream(priority=greatest.value)
        slo = torch.cuda.Stream(priority=least.value)
        p_hi = ctypes.c_int(0); p_lo = ctypes.c_int(0)
        hip.hipStreamGetPriority(shi.stream_ptr if hasattr(shi, 'stream_ptr') else shi.cuda_stream,
                                 ctypes.byref(p_hi))
        hip.hipStreamGetPriority(slo.stream_ptr if hasattr(slo, 'stream_ptr') else slo.cuda_stream,
                                 ctypes.byref(p_lo))
        res['stream_priorities'] = {'high_req': greatest.value, 'high_got': p_hi.value,
                                    'low_req': least.value, 'low_got': p_lo.value}
    except Exception as ex:
        res['error'] = f'{type(ex).__name__}: {ex}'[:250]
    prog(f"571 setup: {res}")
    # effect: long chain on low-priority stream; short GEMMs on the other stream
    try:
        al, bl, sal, sbl = mk(512, 512, 32768, seed=5)
        as_, bs, sas, sbs = mk(512, 512, 512, seed=6)
        def arm(short_stream):
            sL = torch.cuda.Stream(priority=least.value)
            out = {}
            with torch.cuda.stream(sL):
                eL0 = torch.cuda.Event(enable_timing=True); eL1 = torch.cuda.Event(enable_timing=True)
                eL0.record()
                for _ in range(6): smm(al, bl, sal, sbl)
                eL1.record()
            with torch.cuda.stream(short_stream):
                eS0 = torch.cuda.Event(enable_timing=True); eS1 = torch.cuda.Event(enable_timing=True)
                eS0.record()
                for _ in range(6): smm(as_, bs, sas, sbs)
                eS1.record()
            torch.cuda.synchronize()
            out['short_kernel_ms'] = eS0.elapsed_time(eS1)
            out['long_kernel_ms'] = eL0.elapsed_time(eL1)
            return out
        res['short_on_high'] = arm(torch.cuda.Stream(priority=greatest.value))
        res['short_on_low'] = arm(torch.cuda.Stream(priority=least.value))
        res['short_on_default_prio'] = arm(torch.cuda.Stream(priority=0)) if greatest.value <= 0 <= least.value or True else None
    except Exception as ex:
        res['arm_error'] = f'{type(ex).__name__}: {ex}'[:250]
    prog(f"571 arms: { {k: v for k, v in res.items() if k.startswith('short')} }")
    R['s571'] = res; prog('s571 done')

# ---------- #572 launch order under memory pressure ----------
if not done('s572'):
    total = torch.cuda.get_device_properties(0).total_memory
    filler = torch.empty(int(total * 0.70), dtype=torch.uint8, device=dev)
    ax, bx, sax, sbx = mk(512, 512, 512, seed=21)
    ay, by, say, sby = mk(1024, 1024, 1024, seed=22)
    res = {}
    for order in ('XY', 'YX'):
        s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
        def run(order=order, s1=s1, s2=s2):
            if order == 'XY':
                with torch.cuda.stream(s1): smm(ax, bx, sax, sbx)
                with torch.cuda.stream(s2): smm(ay, by, say, sby)
            else:
                with torch.cuda.stream(s1): smm(ay, by, say, sby)
                with torch.cuda.stream(s2): smm(ax, bx, sax, sbx)
        res[order] = kern_names(run)
        prog(f"572 {order}: {list(res[order].keys())}")
    del filler
    torch.cuda.empty_cache()
    R['s572'] = res; prog('s572 done')

# ---------- #573 event dependency ----------
if not done('s573'):
    a, b, sa, sb = mk(1024, 1024, 1024)
    def dep():
        sA, sB = torch.cuda.Stream(), torch.cuda.Stream()
        with torch.cuda.stream(sA):
            for _ in range(10): smm(a, b, sa, sb)
        ev = torch.cuda.Event(); ev.record(sA)
        sB.wait_event(ev)
        with torch.cuda.stream(sB):
            for _ in range(10): smm(a, b, sa, sb)
    def indep():
        sA, sB = torch.cuda.Stream(), torch.cuda.Stream()
        with torch.cuda.stream(sA):
            for _ in range(10): smm(a, b, sa, sb)
        with torch.cuda.stream(sB):
            for _ in range(10): smm(a, b, sa, sb)
    single = evtime(lambda: smm(a, b, sa, sb))
    R['s573'] = {'single_ms': single, 'dependent_wall_ms': walltime(dep, reps=3),
                 'independent_wall_ms': walltime(indep, reps=3)}
    prog(f"573: {R['s573']}")

# ---------- #617 default vs non-blocking stream ----------
if not done('s617'):
    al, bl, sal, sbl = mk(512, 512, 32768, seed=5)
    a, b, sa, sb = mk(512, 512, 512, seed=6)
    res = {}
    sA = torch.cuda.Stream()
    with torch.cuda.stream(sA):
        for _ in range(6): smm(al, bl, sal, sbl)
    # now launch on default stream while A is busy
    w0 = time.perf_counter(); smm(a, b, sa, sb); torch.cuda.synchronize()
    res['second_on_default_wall_ms'] = (time.perf_counter() - w0) * 1000
    sA2 = torch.cuda.Stream()
    with torch.cuda.stream(sA2):
        for _ in range(6): smm(al, bl, sal, sbl)
    sB = torch.cuda.Stream()
    w0 = time.perf_counter()
    with torch.cuda.stream(sB): smm(a, b, sa, sb)
    torch.cuda.synchronize()
    res['second_on_created_wall_ms'] = (time.perf_counter() - w0) * 1000
    res['long_chain_ms'] = evtime(lambda: smm(al, bl, sal, sbl)) * 6
    res['small_solo_ms'] = evtime(lambda: smm(a, b, sa, sb))
    R['s617'] = res; prog(f"617: {res}")

# ---------- #618 mixed workload split ----------
if not done('s618'):
    a, b, sa, sb = mk(1024, 1024, 1024)
    big = torch.randn(64 * 1024 * 1024, device=dev)
    def gemms():
        for _ in range(20): smm(a, b, sa, sb)
    def copies():
        for _ in range(20): big.mul_(1.0001)
    def serial():
        gemms(); copies()
    def split():
        s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
        with torch.cuda.stream(s1): gemms()
        with torch.cuda.stream(s2): copies()
    R['s618'] = {'serial_ms': walltime(serial, reps=3), 'split_ms': walltime(split, reps=3),
                 'gemm_only_ms': walltime(gemms, reps=3), 'copy_only_ms': walltime(copies, reps=3)}
    prog(f"618: {R['s618']}")

# ---------- #623 batched vs streams grid ----------
if not done('s623'):
    res = {'batched_lane_ok': R.get('batched', {}).get('batched_ok')}
    a, b, sa, sb = mk(512, 512, 512)
    TOT = 64
    for S in (1, 2, 4, 8):
        streams = [torch.cuda.Stream() for _ in range(S)]
        def run(streams=streams):
            for i in range(TOT):
                with torch.cuda.stream(streams[i % len(streams)]): smm(a, b, sa, sb)
        res[f'streams{S}'] = walltime(run, reps=3, warm=1)
    if res['batched_lane_ok']:
        for BB in (1, 4, 16, 64):
            g = torch.Generator(device=dev).manual_seed(3)
            A = (torch.randn(BB, 512, 512, generator=g, device=dev) * 0.5).to(E4).contiguous()
            Bm = (torch.randn(BB, 512, 512, generator=g, device=dev) * 0.5).to(E4).contiguous()
            sa2 = torch.tensor([0.05], device=dev); sb2 = torch.tensor([0.05], device=dev)
            reps = TOT // BB
            def run(A=A, Bm=Bm, reps=reps):
                for _ in range(reps):
                    torch._scaled_mm(A, Bm.transpose(1, 2), scale_a=sa2, scale_b=sb2, out_dtype=torch.float32)
            res[f'batch{BB}'] = walltime(run, reps=3, warm=1)
    prog(f"623: {res}")
    R['s623'] = res; prog('s623 done')

# ---------- #585/#588/#587 torch graphs ----------
if not done('graphs'):
    res = {}
    a, b, sa, sb = mk(512, 512, 512, seed=31)
    ref = smm(a, b, sa, sb); torch.cuda.synchronize()
    try:
        sA, sB, sSa, sSb = a.clone(), b.clone(), sa.clone(), sb.clone()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            sOut = smm(sA, sB, sSa, sSb)
        g.replay(); torch.cuda.synchronize()
        res['capture_ok'] = True
        res['replay_rel'] = float(((sOut - ref).norm() / ref.norm()).item())
        res['replay_bitwise'] = bool(torch.equal(sOut, ref))
        res['replay_ms'] = evtime(lambda: g.replay(), reps=7)
        res['direct_ms'] = evtime(lambda: smm(a, b, sa, sb), reps=7)
        # #587: mutate static inputs in place, replay, compare with direct on new data
        a2, b2, _, _ = mk(512, 512, 512, seed=32)
        sA.copy_(a2); sB.copy_(b2)
        ref2 = smm(a2, b2, sa, sb); torch.cuda.synchronize()
        g.replay(); torch.cuda.synchronize()
        res['mutated_replay_rel'] = float(((sOut - ref2).norm() / ref2.norm()).item())
        res['mutated_bitwise'] = bool(torch.equal(sOut, ref2))
    except Exception as ex:
        res['capture_ok'] = False; res['error'] = f'{type(ex).__name__}: {ex}'[:300]
    prog(f"graphs pure: {res}")
    # mixed graph FP8 + BF16
    try:
        x = torch.randn(512, 512, device=dev, dtype=torch.bfloat16)
        w = torch.randn(512, 512, device=dev, dtype=torch.bfloat16)
        refm1 = smm(a, b, sa, sb)
        refm = refm1.to(torch.bfloat16) @ w
        sA2, sB2 = a.clone(), b.clone()
        gm = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gm):
            o1 = smm(sA2, sB2, sa, sb)
            o2 = o1.to(torch.bfloat16) @ w
        gm.replay(); torch.cuda.synchronize()
        res['mixed_ok'] = True
        res['mixed_rel'] = float(((o2.float() - refm.float()).norm() / refm.float().norm()).item())
        res['mixed_fp8_node_bitwise'] = bool(torch.equal(o1, refm1))
    except Exception as ex:
        res['mixed_ok'] = False; res['mixed_error'] = f'{type(ex).__name__}: {ex}'[:300]
    prog(f"graphs mixed: ok={res.get('mixed_ok')}")
    R['graphs'] = res; prog('graphs done')

# ---------- #634 graph break-even ----------
if not done('s634'):
    a, b, sa, sb = mk(128, 128, 128, seed=41)
    for _ in range(3): smm(a, b, sa, sb)
    torch.cuda.synchronize()
    t_cap = []
    for _ in range(5):
        sA, sB = a.clone(), b.clone()
        w0 = time.perf_counter()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): _o = smm(sA, sB, sa, sb)
        torch.cuda.synchronize()
        t_cap.append((time.perf_counter() - w0) * 1000)
    def launch_wall(fn, n=200):
        torch.cuda.synchronize(); w0 = time.perf_counter()
        for _ in range(n): fn()
        torch.cuda.synchronize(); return (time.perf_counter() - w0) * 1000 / n
    lw_direct = launch_wall(lambda: smm(a, b, sa, sb))
    lw_replay = launch_wall(lambda: g.replay())
    t_cap.sort()
    R['s634'] = {'capture_instantiate_ms': t_cap[len(t_cap)//2], 'direct_launch_wall_ms': lw_direct,
                 'replay_launch_wall_ms': lw_replay,
                 'saving_per_replay_ms': lw_direct - lw_replay,
                 'breakeven_replays': (t_cap[len(t_cap)//2] / (lw_direct - lw_replay)) if lw_direct > lw_replay else None}
    prog(f"634: {R['s634']}")

# ---------- #642 preemption ----------
if not done('s642'):
    al, bl, sal, sbl = mk(512, 512, 65536, seed=5)
    as_, bs, sas, sbs = mk(512, 512, 512, seed=6)
    least = ctypes.c_int(0); greatest = ctypes.c_int(0)
    try:
        hip = ctypes.CDLL('libamdhip64.so')
        hip.hipDeviceGetStreamPriorityRange(ctypes.byref(least), ctypes.byref(greatest))
        lo_p, hi_p = least.value, greatest.value
    except Exception:
        lo_p, hi_p = 0, 0
    ref_long = smm(al, bl, sal, sbl); torch.cuda.synchronize()
    sL = torch.cuda.Stream(priority=lo_p)
    eL = torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(sL):
        for _ in range(3): oL = smm(al, bl, sal, sbl)
        eL.record()
    sH = torch.cuda.Stream(priority=hi_p)
    eH = torch.cuda.Event(enable_timing=True)
    w0 = time.perf_counter()
    with torch.cuda.stream(sH):
        oS = smm(as_, bs, sas, sbs); eH.record()
    # poll order of completion
    order = []
    while not order or len(order) < 2:
        if eH.query() and 'short' not in order: order.append('short')
        if eL.query() and 'long' not in order: order.append('long')
        if time.perf_counter() - w0 > 10: break
    torch.cuda.synchronize()
    R['s642'] = {'completion_order': order, 'long_bitwise_vs_solo': bool(torch.equal(oL, ref_long)),
                 'priorities': {'low': lo_p, 'high': hi_p}}
    prog(f"642: {R['s642']}")

prog('state_torch1 COMPLETE')
