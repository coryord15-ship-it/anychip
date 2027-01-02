#!/usr/bin/env python3
"""FP8-2000 session 7, state_torch3a: STATE warm-up / interleave / drift /
Triton labs. Checkpointed to ~/fp8-2000-run-out/state_torch3a.json."""
import os, sys
VP = os.path.expanduser('~/torch211-venv')
if os.path.realpath(sys.prefix) != os.path.realpath(VP):
    os.execv(os.path.join(VP, 'bin', 'python'), [os.path.join(VP, 'bin', 'python')] + sys.argv)
import json, subprocess, time
import torch
t0 = time.time()
OUTD = os.path.expanduser('~/fp8-2000-run-out'); os.makedirs(OUTD, exist_ok=True)
OUT = f'{OUTD}/state_torch3a.json'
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
def single(fn):
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    s.record(); r = fn(); e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e), r

# ---------- #574 fresh-process first call (subprocess) ----------
if not done('s574'):
    code = (
        "import os,sys,time\n"
        f"sys.argv=['x']\n"
        "t0=time.perf_counter()\n"
        "import torch\n"
        "t_imp=time.perf_counter()-t0\n"
        "E4=torch.float8_e4m3fn\n"
        "g=torch.Generator(device='cuda').manual_seed(1)\n"
        "a=(torch.randn(512,512,generator=g,device='cuda')*0.5).to(E4).contiguous()\n"
        "b=(torch.randn(512,512,generator=g,device='cuda')*0.5).to(E4).contiguous()\n"
        "sa=torch.tensor([0.05],device='cuda'); sb=torch.tensor([0.05],device='cuda')\n"
        "torch.cuda.synchronize()\n"
        "ts=[]\n"
        "for i in range(6):\n"
        "    s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)\n"
        "    w=time.perf_counter(); s.record(); torch._scaled_mm(a,b.t(),scale_a=sa,scale_b=sb,out_dtype=torch.float32); e.record(); torch.cuda.synchronize()\n"
        "    ts.append((s.elapsed_time(e),(time.perf_counter()-w)*1000))\n"
        "print('IMPORT_S', round(t_imp,3)); print('CALLS', [(round(x[0],4), round(x[1],3)) for x in ts])\n"
    )
    r = subprocess.run([os.path.join(VP, 'bin', 'python'), '-c', code], capture_output=True, text=True, timeout=600)
    R['s574'] = {'stdout_tail': r.stdout.strip()[-500:], 'rc': r.returncode, 'stderr_tail': r.stderr.strip()[-200:]}
    prog(f"574: {R['s574']['stdout_tail']}")

# ---------- #575 first vs second call, fresh shapes ----------
if not done('s575'):
    res = {}
    for shape in ((384, 384, 384), (640, 640, 640), (896, 896, 896), (320, 320, 1280), (1152, 1152, 576), (2048, 512, 1024)):
        a, b, sa, sb = mk(*shape, seed=hash(shape) % 1000)
        t1, _ = single(lambda: smm(a, b, sa, sb))
        t2, _ = single(lambda: smm(a, b, sa, sb))
        tsteady = evtime(lambda: smm(a, b, sa, sb), reps=5, warm=0)
        res[f'{shape}'] = {'first_ms': t1, 'second_ms': t2, 'steady_ms': tsteady}
        prog(f"575 {shape}: first={t1:.3f} second={t2:.3f} steady={tsteady:.4f}")
    R['s575'] = res; prog('s575 done')

# ---------- #580 pre-warm arms (torch) ----------
if not done('s580'):
    res = {}
    a, b, sa, sb = mk(704, 704, 704, seed=77)
    t_no, _ = single(lambda: smm(a, b, sa, sb))
    a2, b2, sa2, sb2 = mk(288, 288, 288, seed=78)
    smm(a2, b2, sa2, sb2); torch.cuda.synchronize()
    a3, b3, sa3, sb3 = mk(832, 832, 832, seed=79)
    t_dummy_other_shape, _ = single(lambda: smm(a3, b3, sa3, sb3))
    t_after_dummy, _ = single(lambda: smm(a3, b3, sa3, sb3))
    res['target_first_no_prewarm_ms'] = t_no
    res['other_shape_first_after_dummy_ms'] = t_dummy_other_shape
    res['other_shape_second_ms'] = t_after_dummy
    res['target_steady_ms'] = evtime(lambda: smm(a, b, sa, sb), reps=5, warm=0)
    prog(f"580: {res}")
    R['s580'] = res; prog('s580 done')

# ---------- Triton kernel ----------
import triton
import triton.language as tl
@triton.jit
def gemm_kernel(pa, pb, pc, M, N, K, sam, sak, sbn, sbk, scm, scn,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                TA: tl.constexpr, TB: tl.constexpr):
    pid_m = tl.program_id(0); pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        if TA:
            a = tl.load(pa + (k + rk)[None, :] * sak + rm[:, None] * sam)
            a = tl.trans(a)
        else:
            a = tl.load(pa + rm[:, None] * sam + (k + rk)[None, :] * sak)
        if TB:
            b = tl.load(pb + rn[None, :] * sbn + (k + rk)[:, None] * sbk)
        else:
            b = tl.load(pb + (k + rk)[None, :] * sbk + rn[:, None] * sbn)
            b = tl.trans(b)
        acc += tl.dot(a, b)
    tl.store(pc + rm[:, None] * scm + rn[None, :] * scn, acc)

def triton_gemm(a, b, BM=64, BN=64, BK=64, TA=False, TB=True, out=None):
    # a: (M,K) fp8 row-major; b: (N,K) fp8 row-major. TB=True reads b as (K,N) via strides.
    M, K = a.shape; N = b.shape[0]
    if out is None: out = torch.empty(M, N, device=dev, dtype=torch.float32)
    grid = (M // BM, N // BN)
    gemm_kernel[grid](a, b, out, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                      out.stride(0), out.stride(1), BM=BM, BN=BN, BK=BK, TA=TA, TB=TB)
    return out

# ---------- #576 orientations, Triton first calls ----------
if not done('s576'):
    res = {}
    a, b, sa, sb = mk(512, 512, 512, seed=21)
    ref = (a.float() @ b.float().t()) * 0.0025
    for (ta, tb) in ((False, True), (False, False), (True, True), (True, False)):
        # orientation variants need matching memory layouts:
        # TA=False: a read (M,K); TA=True: a read as (K,M) from a.t() buffer
        aa = a.t().contiguous() if ta else a
        bb = b if tb else b.t().contiguous()
        # for TB=False the kernel loads b (N,K)->trans; pass b (N,K) with TB=False
        # for TA=True pass a.t() (K,M) buffer; kernel transposes the tile
        try:
            t1, o = single(lambda: triton_gemm(aa, bb, TA=ta, TB=tb))
            rel = float(((o - ref).norm() / ref.norm()).item())
            t2 = evtime(lambda: triton_gemm(aa, bb, TA=ta, TB=tb), reps=3, warm=1)
            res[f'TA{int(ta)}_TB{int(tb)}'] = {'first_ms': t1, 'steady_ms': t2, 'rel_vs_math_ref': rel}
        except Exception as ex:
            res[f'TA{int(ta)}_TB{int(tb)}'] = {'error': f'{type(ex).__name__}: {ex}'[:200]}
        prog(f"576 TA={ta} TB={tb}: {res[f'TA{int(ta)}_TB{int(tb)}']}")
    R['s576'] = res; prog('s576 done')

# ---------- #577 config keying ----------
if not done('s577'):
    res = {}
    a1, b1, _, _ = mk(512, 512, 512, seed=31)
    t1, _ = single(lambda: triton_gemm(a1, b1))
    a2, b2, _, _ = mk(768, 512, 512, seed=32)   # different M, same config/grid pattern
    t2, _ = single(lambda: triton_gemm(a2, b2))
    a3, b3, _, _ = mk(512, 512, 1024, seed=33)  # different K (runtime arg)
    t3, _ = single(lambda: triton_gemm(a3, b3))
    t4, _ = single(lambda: triton_gemm(a1, b1, BM=128, BN=128, BK=32))  # new constexpr config
    t5, _ = single(lambda: triton_gemm(a1, b1))
    res = {'first_cfg_ms': t1, 'new_shape_same_cfg_ms': t2, 'new_K_same_cfg_ms': t3,
           'new_cfg_ms': t4, 'back_to_first_cfg_ms': t5,
           'steady_ms': evtime(lambda: triton_gemm(a1, b1), reps=3, warm=1)}
    prog(f"577: {res}")
    R['s577'] = res; prog('s577 done')

# ---------- #578 Triton cache dir arms (subprocess) ----------
if not done('s578'):
    code = (
        "import os,sys,time\n"
        "t0=time.perf_counter()\n"
        "import torch, triton, triton.language as tl\n"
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
    cache = os.path.expanduser('~/fp8-state/triton-cache-test')
    for tag, env_extra in (('cold', {'TRITON_CACHE_DIR': cache + '-cold'}),
                           ('warm1', {'TRITON_CACHE_DIR': cache + '-warm'}),
                           ('warm2', {'TRITON_CACHE_DIR': cache + '-warm'})):
        env = dict(os.environ); env.update(env_extra)
        r = subprocess.run([os.path.join(VP, 'bin', 'python'), '-c', code], capture_output=True, text=True, timeout=600, env=env)
        line = [x for x in r.stdout.splitlines() if 'FIRST_CALL_MS' in x]
        arms[tag] = line[0] if line else f'rc={r.returncode} err={r.stderr[-200:]}'
        prog(f"578 {tag}: {arms[tag]}")
    R['s578'] = arms; prog('s578 done')

# ---------- #590 persistent vs launched small GEMMs (Triton) ----------
if not done('s590'):
    res = {}
    try:
        @triton.jit
        def persist_kernel(pa, pb, pc, Bsz, M, N, K, sam, sak, sbn, sbk, scm, scn,
                           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, NPROG: tl.constexpr):
            pid = tl.program_id(0)
            tiles_m = M // BM; tiles_n = N // BN
            total = Bsz * tiles_m * tiles_n
            rm0 = tl.arange(0, BM); rn0 = tl.arange(0, BN); rk = tl.arange(0, BK)
            for item in range(pid, total, NPROG):
                bb = item // (tiles_m * tiles_n)
                tm = (item // tiles_n) % tiles_m
                tn = item % tiles_n
                rm = tm * BM + rm0; rn = tn * BN + rn0
                acc = tl.zeros((BM, BN), dtype=tl.float32)
                for kk in range(0, K, BK):
                    av = tl.load(pa + bb * sam * M + rm[:, None] * sam + (kk + rk)[None, :] * sak)
                    bv = tl.load(pb + bb * sbn * N + rn[None, :] * sbn + (kk + rk)[:, None] * sbk)
                    acc += tl.dot(av, bv)
                tl.store(pc + bb * scm * M + rm[:, None] * scm + rn[None, :] * scn, acc)
        Bsz, M, N, K = 64, 128, 128, 128
        g = torch.Generator(device=dev).manual_seed(5)
        A = (torch.randn(Bsz, M, K, generator=g, device=dev) * 0.5).to(E4).contiguous()
        Bm = (torch.randn(Bsz, N, K, generator=g, device=dev) * 0.5).to(E4).contiguous()
        C1 = torch.empty(Bsz, M, N, device=dev, dtype=torch.float32)
        def launched():
            for i in range(Bsz):
                triton_gemm(A[i], Bm[i], BM=128, BN=128, BK=64, out=C1[i])
        t_launch = evtime(launched, reps=5)
        C2 = torch.empty(Bsz, M, N, device=dev, dtype=torch.float32)
        def persistent():
            persist_kernel[(64,)](A, Bm, C2, Bsz, M, N, K, A.stride(1), A.stride(2), Bm.stride(1), Bm.stride(2),
                                  C2.stride(1), C2.stride(2), BM=128, BN=128, BK=64, NPROG=64)
        t_pers = evtime(persistent, reps=5)
        launched(); persistent(); torch.cuda.synchronize()
        ref = torch.stack([smm(A[i], Bm[i], torch.tensor([0.05], device=dev), torch.tensor([0.05], device=dev)) for i in range(Bsz)]) / 0.0025
        res['launched_ms'] = t_launch; res['persistent_ms'] = t_pers
        res['launched_rel_vs_torch'] = float(((C1 - ref).norm() / ref.norm()).item())
        res['persistent_rel_vs_torch'] = float(((C2 - ref).norm() / ref.norm()).item())
        res['two_arms_bitwise'] = bool(torch.equal(C1, C2))
    except Exception as ex:
        res['error'] = f'{type(ex).__name__}: {ex}'[:300]
    prog(f"590: {res}")
    R['s590'] = res; prog('s590 done')

# ---------- #592/#594 interleave ratios and sequences (torch) ----------
if not done('s592'):
    a, b, sa, sb = mk(512, 512, 512, seed=41)
    x = torch.randn(512, 512, device=dev, dtype=torch.bfloat16)
    w = torch.randn(512, 512, device=dev, dtype=torch.bfloat16)
    def fp8_series(n, bf16_between):
        ts = []
        for i in range(n):
            t, _ = single(lambda: smm(a, b, sa, sb)); ts.append(t)
            for _ in range(bf16_between): x @ w
        torch.cuda.synchronize()
        ts.sort(); return ts[len(ts)//2]
    res = {'pure_fp8_ms': fp8_series(15, 0), 'ratio_1to1_ms': fp8_series(15, 1),
           'ratio_1to4_ms': fp8_series(15, 4)}
    def bf16_series(n, fp8_between):
        ts = []
        for i in range(n):
            t, _ = single(lambda: x @ w); ts.append(t)
            for _ in range(fp8_between): smm(a, b, sa, sb)
        torch.cuda.synchronize()
        ts.sort(); return ts[len(ts)//2]
    res['bf16_pure_ms'] = bf16_series(15, 0); res['bf16_after_fp8_ms'] = bf16_series(15, 4)
    # #594: FP8, BF16, FP8 - second FP8 vs FP8,FP8 control
    seq1 = []
    for _ in range(9):
        t1, _ = single(lambda: smm(a, b, sa, sb)); x @ w; t2, _ = single(lambda: smm(a, b, sa, sb))
        seq1.append(t2)
    seq0 = []
    for _ in range(9):
        smm(a, b, sa, sb); t2, _ = single(lambda: smm(a, b, sa, sb))
        seq0.append(t2)
    seq1.sort(); seq0.sort()
    res['s594_second_fp8_after_bf16_ms'] = seq1[len(seq1)//2]
    res['s594_second_fp8_after_fp8_ms'] = seq0[len(seq0)//2]
    prog(f"592/594: {res}")
    R['s592'] = res; prog('s592 done')

# ---------- #595 FP8 after big BF16 vs after idle ----------
if not done('s595'):
    a, b, sa, sb = mk(512, 512, 512, seed=51)
    xb = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
    wb = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
    base = evtime(lambda: smm(a, b, sa, sb), reps=7)
    after_bf16 = []
    for _ in range(5):
        for _ in range(10): xb @ wb
        t, _ = single(lambda: smm(a, b, sa, sb)); after_bf16.append(t)
    after_idle = []
    for _ in range(3):
        torch.cuda.synchronize(); time.sleep(2.0)
        t, _ = single(lambda: smm(a, b, sa, sb)); after_idle.append(t)
    R['s595'] = {'steady_ms': base, 'after_big_bf16_ms': after_bf16, 'after_2s_idle_ms': after_idle}
    prog(f"595: {R['s595']}")

# ---------- #601 Triton fixed config under memory pressure ----------
if not done('s601'):
    a, b, _, _ = mk(512, 512, 512, seed=61)
    t_clean = evtime(lambda: triton_gemm(a, b), reps=5)
    total = torch.cuda.get_device_properties(0).total_memory
    filler = torch.empty(int(total * 0.85), dtype=torch.uint8, device=dev)
    t_press = evtime(lambda: triton_gemm(a, b), reps=5)
    del filler; torch.cuda.empty_cache()
    R['s601'] = {'clean_ms': t_clean, 'under_85pct_ms': t_press}
    prog(f"601: {R['s601']}")

# ---------- #609 calls to steady (torch + triton series) ----------
if not done('s609'):
    res = {}
    a, b, sa, sb = mk(448, 448, 448, seed=71)
    series = []
    for i in range(30):
        t, _ = single(lambda: smm(a, b, sa, sb)); series.append(round(t, 4))
    res['torch_series'] = series
    a2, b2, _, _ = mk(448, 448, 448, seed=72)
    series2 = []
    for i in range(30):
        t, _ = single(lambda: triton_gemm(a2, b2, BM=64, BN=64, BK=64)); series2.append(round(t, 4))
    res['triton_series'] = series2
    prog(f"609: torch[:6]={series[:6]} triton[:6]={series2[:6]}")
    R['s609'] = res; prog('s609 done')

# ---------- #610 long-run drift + thermals ----------
if not done('s610'):
    a, b, sa, sb = mk(1024, 1024, 1024, seed=81)
    blocks = []; smi = []
    for blk in range(12):
        ts = []
        for i in range(250):
            t, _ = single(lambda: smm(a, b, sa, sb)); ts.append(t)
        ts.sort(); blocks.append(round(ts[len(ts)//2], 4))
        if blk % 4 == 0:
            try:
                out = subprocess.run(['rocm-smi', '--showtemp', '--showclocks'], capture_output=True, text=True, timeout=30).stdout
                smi.append(out.replace('\n', ' | ')[:300])
            except Exception as ex:
                smi.append(f'smi fail: {ex}'[:100])
        prog(f"610 block {blk}: median={blocks[-1]}")
    R['s610'] = {'block_medians_ms': blocks, 'rocm_smi_samples': smi}
    prog('s610 done')

# ---------- #611 idle gaps ----------
if not done('s611'):
    a, b, sa, sb = mk(512, 512, 512, seed=91)
    base = evtime(lambda: smm(a, b, sa, sb), reps=7)
    res = {'steady_ms': base}
    for gap in (0.01, 0.1, 1.0, 10.0, 60.0):
        if gap >= 5:
            end = time.time() + gap
            while time.time() < end:
                prog(f'611 gap {gap}s in progress ({max(0, end - time.time()):.0f}s left)')
                time.sleep(min(5, max(0.1, end - time.time())))
        else:
            time.sleep(gap)
        t, _ = single(lambda: smm(a, b, sa, sb))
        t2 = evtime(lambda: smm(a, b, sa, sb), reps=3, warm=0)
        res[f'gap{gap}'] = {'first_after_ms': t, 'next3_median_ms': t2}
        prog(f"611 gap={gap}: first={t:.4f} next={t2:.4f}")
    R['s611'] = res; prog('s611 done')

# ---------- #616 Triton kernel inside torch graph ----------
if not done('s616'):
    res = {}
    a, b, _, _ = mk(512, 512, 512, seed=95)
    try:
        sa2, sb2 = a.clone(), b.clone()
        out_static = torch.empty(512, 512, device=dev, dtype=torch.float32)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            triton_gemm(sa2, sb2, out=out_static)
        g.replay(); torch.cuda.synchronize()
        ref = triton_gemm(a, b)
        res['triton_capture_ok'] = True
        res['replay_bitwise'] = bool(torch.equal(out_static, ref))
    except Exception as ex:
        res['triton_capture_ok'] = False; res['error'] = f'{type(ex).__name__}: {ex}'[:250]
    prog(f"616: {res}")
    R['s616'] = res; prog('s616 done')

prog('state_torch3a COMPLETE')
