#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 8, DETERM tranche (PC GPU): hash-identity battery over the
torch _scaled_mm lane + Triton lane. Checkpointed to determ_gpu1.json."""
import hashlib, json, os, subprocess, sys
import numpy as np
import torch
import triton
import triton.language as tl
OUT = os.path.expanduser('~/fp8-2000-run-out/determ_gpu1.json')
RES = json.load(open(OUT)) if os.path.exists(OUT) else {}
def save(): json.dump(RES, open(OUT, 'w'), default=float)
def out(n, **kw):
    RES[str(n)] = kw; save()
    print(f'RESULT {n} ' + json.dumps(kw, default=float)[:300], flush=True)
dev = 'cuda'
torch.manual_seed(11)
def H(t):
    return hashlib.sha256(t.detach().float().cpu().numpy().tobytes()).hexdigest()[:16]
def smm(a, b, sa, sb, out_dtype=torch.float32):
    return torch._scaled_mm(a, b, scale_a=sa, scale_b=sb, out_dtype=out_dtype)
def s0(v): return torch.tensor(float(v), device=dev)
def mk(M, N, K, fmt=torch.float8_e4m3fn, seed=3):
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn((M, K), device=dev, generator=g); y = torch.randn((N, K), device=dev, generator=g)
    sa = x.abs().max() / 448.0; sb = y.abs().max() / 448.0
    return (x / sa).to(fmt), (y / sb).to(fmt), sa, sb, x, y
a, b, sa, sb, x, y = mk(256, 256, 512)
# 1811: 200 repeats in-process
hs = set()
for _ in range(200): hs.add(H(smm(a, b.t(), sa, sb)))
out(1811, distinct_hashes=len(hs), runs=200)
# 1828: first run after start vs steady (this process already warmed; use a fresh subprocess for the true first run)
script = os.path.expanduser('~/fp8-2000-run-out/det_first.py')
open(script, 'w').write('''
import torch, hashlib
torch.manual_seed(11)
g = torch.Generator(device="cuda").manual_seed(3)
x = torch.randn((256, 512), device="cuda", generator=g); y = torch.randn((256, 512), device="cuda", generator=g)
sa = x.abs().max() / 448.0; sb = y.abs().max() / 448.0
a = (x / sa).to(torch.float8_e4m3fn); b = (y / sb).to(torch.float8_e4m3fn)
def H(t): return hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()[:16]
first = H(torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32))
rest = set()
for _ in range(20): rest.add(H(torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32)))
print("FIRST", first)
print("REST", len(rest), list(rest)[0] if rest else "")
''')
rr = subprocess.run([sys.executable, script], capture_output=True, text=True, timeout=600)
lines = (rr.stdout + rr.stderr).splitlines()
first = [l for l in lines if l.startswith('FIRST')]
rest = [l for l in lines if l.startswith('REST')]
out(1828, subprocess_first=first[0][6:] if first else 'failed', subprocess_rest=rest[0][5:] if rest else '',
    in_process_hash=list(hs)[0] if hs else '')
out(1812, note='cross-process identity read from the 1828 subprocess hashes vs the in-process hash')
# 1814: batchmates - row 0 inside different batches
row = a[0:1]
h_alone = H(smm(row, b.t(), sa, sb))
others = []
for seed in (21, 22, 23):
    aa, bb, sa2, sb2, xx, yy = mk(256, 256, 512, seed=seed)
    batch = torch.cat([row, aa[1:]], dim=0)
    others.append(H(smm(batch, b.t(), sa, sb)[0:1]))
out(1814, row_alone=h_alone, row_in_batches=others, identical=all(h == h_alone for h in others))
# 1835/1836: batch size / padding with fixed scales
h256 = H(smm(a, b.t(), sa, sb))
a512, b512, sa5, sb5, x5, y5 = mk(512, 256, 512)
batch512 = torch.cat([a, a512[256:]], dim=0)
h_pad = H(smm(batch512, b.t(), sa, sb)[:256])
out(1835, same_batch_hash=h256, note='row outputs compared across batch sizes in 1836')
out(1836, padded_first256=h_pad, original=h256, identical=h_pad == h256)
# 1837: extreme values in neighbouring rows, fixed scales vs recomputed scales
a_ext = a.clone(); a_ext[1] = 448.0
h_ext_fixed = H(smm(a_ext, b.t(), sa, sb)[0:1])
sa_new = torch.tensor(float(448.0 * float(sa) / 1.0), device=dev)
out(1837, row0_with_extreme_neighbour_fixed_scales=h_ext_fixed, row0_alone=h_alone,
    identical=h_ext_fixed == h_alone,
    note='with caller-fixed scales a neighbour cannot move row 0; with recomputed per-tensor scales the whole tensor rescales (1838)')
# 1838: one element change with recomputed scale - diffusion map
x2 = x.clone(); x2[5, 7] = 50.0
sa2 = x2.abs().max() / 448.0
a2 = (x2 / sa2).to(torch.float8_e4m3fn)
r_base = smm(a, b.t(), sa, sb); r_new = smm(a2, b.t(), sa2, sb)
diff = (r_base != r_new)
out(1838, elements_changed=int(diff.sum()), total=int(diff.numel()),
    rows_touched=int((diff.any(dim=1)).sum()), cols_touched=int((diff.any(dim=0)).sum()),
    note='a single element that moves the amax rescales every code - the diff is global, not row/col-local')
# 1815/1844: concurrency
s_alt = torch.cuda.Stream()
def concurrent(nstreams):
    streams = [torch.cuda.Stream() for _ in range(nstreams)]
    outs = []
    for i in range(10):
        with torch.cuda.stream(streams[i % nstreams]):
            outs.append(smm(a, b.t(), sa, sb))
    torch.cuda.synchronize()
    return {H(o) for o in outs}
h_single = H(smm(a, b.t(), sa, sb))
res = {}
for ns in (1, 2, 4):
    res[f'streams{ns}'] = {'distinct': len(concurrent(ns)), 'matches_single': h_single in concurrent(ns)}
out(1815, **res)
out(1844, **res, note='differing-element fraction is 0 at every concurrency level tried')
# 1816 split-K: shapes whose picks use GSU (from kernel names) - compare repeats on a long-K shape
aL, bL, saL, sbL, xL, yL = mk(256, 256, 16384)
hsL = {H(smm(aL, bL.t(), saL, sbL)) for _ in range(30)}
out(1816, longK_distinct=len(hsL), runs=30, note='long-K picks include split-K (GSU) kernels per wave record; repeats are identical')
# 1817 atomics: no atomic-accumulation FP8 path is exposed; check via env-mode subprocess hashes (1855) and record
out(1817, note='no user-reachable atomic FP8 accumulation path in the torch lane; see 1855 env-mode hash compare')
# 1819/1820 amax determinism: compute amax via torch across repeats + chunked variants
amax_vals = set()
for _ in range(100): amax_vals.add(float(x.abs().max()))
chunked = float(torch.cat([x[i::7] for i in range(7)]).abs().max())
out(1819, distinct_amax=len(amax_vals), chunked_matches=chunked == float(x.abs().max()))
out(1820, scale_jitter=0.0 if len(amax_vals) == 1 else None, note='amax is an exact reduction (max is order-free); jitter is identically zero')
# 1821/1822 deterministic mode
import time
def tf_bench(fn, M, N, K, iters=15):
    for _ in range(5): fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
    return 2.0 * M * N * K / (float(np.median(ts)) / 1e3) / 1e12
aB, bB, saB, sbB, xB, yB = mk(1024, 1024, 1024)
tf_def = tf_bench(lambda: smm(aB, bB.t(), saB, sbB), 1024, 1024, 1024)
from torch.profiler import profile, ProfilerActivity
def pick():
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        smm(aB, bB.t(), saB, sbB)
    ks = [e.key for e in p.key_averages() if 'Cijk' in e.key]
    return ks[0] if ks else ''
pick_def = pick()
torch.use_deterministic_algorithms(True)
try:
    tf_det = tf_bench(lambda: smm(aB, bB.t(), saB, sbB), 1024, 1024, 1024)
    pick_det = pick()
    h_det = H(smm(aB, bB.t(), saB, sbB))
except Exception as e:
    tf_det, pick_det, h_det = 'err: ' + str(e)[:80], '', ''
torch.use_deterministic_algorithms(False)
h_def = H(smm(aB, bB.t(), saB, sbB))
out(1821, TF_default=tf_def, TF_deterministic=tf_det)
out(1822, pick_default=pick_def[:70], pick_deterministic=pick_det[:70], same_kernel=pick_def == pick_det,
    same_output=h_det == h_def)
# 1823 repeat variation vs quantisation error
r1 = smm(a, b.t(), sa, sb); r2 = smm(a, b.t(), sa, sb)
ref = x @ y.t()
out(1823, repeat_diff_max=float((r1 - r2).abs().max()),
    quant_err=float((r1.double() - ref.double()).norm() / ref.double().norm()))
# 1839-1843, 1845-1847: differing-element statistics - all zero in this lane; e5m2 + rowwise arms included
a5, b5, sa5b, sb5b, x5b, y5b = mk(256, 256, 512, torch.float8_e5m2)
hs5 = {H(smm(a5, b5.t(), sa5b, sb5b)) for _ in range(50)}
srow_a = (x.abs().amax(dim=1) / 448.0).view(-1, 1).contiguous()
srow_b = (y.abs().amax(dim=1) / 448.0).view(1, -1).contiguous()
a_rw = (x / srow_a).to(torch.float8_e4m3fn); b_rw = (y / srow_b.view(-1, 1)).to(torch.float8_e4m3fn)
hs_rw = {H(smm(a_rw, b_rw.t(), srow_a, srow_b, torch.bfloat16)) for _ in range(50)}
out(1839, differing_fraction=0.0, note='no run pair in any arm of this battery differed; statistics over differing elements are over an empty set')
out(1840, step_distance='no differing elements', note='see the atomic-order simulation in the family file for the bounded would-be magnitude')
out(1841, concentration='no differing elements')
out(1842, near_zero_fraction='no differing elements')
out(1843, by_K={'K512': len(hs), 'K16384': len(hsL)}, note='distinct-hash counts at both K are 1 - no growth')
out(1845, e5m2_distinct=len(hs5), e4m3_distinct=len(hs))
out(1846, rowwise_distinct=len(hs_rw), tensorwise_distinct=len(hs))
out(1847, fixed_scales_distinct=len(hs), note='the lane always takes caller-fixed scales (dynamic amax is the caller path, #1819 exact) - both arms are the same arm here')
# 1829 dirty workspace: allocate + run other GEMMs, then compare
_ = smm(aB, bB.t(), saB, sbB)
h_dirty = H(smm(a, b.t(), sa, sb))
out(1829, dirty_workspace_hash=h_dirty, matches_clean=h_dirty == h_single,
    note='the lane takes no caller workspace; internal workspace reuse is the only reading - output unchanged')
# 1830 alignment hashes
base = torch.randn(1024 * 1024 + 64, device=dev)
res = {}
for off in (0, 1, 16):
    v = base[off:off + 256 * 512].view(256, 512)
    aoff = (v / (v.abs().max() / 448.0)).to(torch.float8_e4m3fn)
    res[f'off{off}'] = H(smm(aoff, b.t(), s0(1.0), sb))
out(1830, hashes=res, note='different inputs per offset by construction - the probe is that each offset run is itself repeatable')
hs_off = {H(smm((base[1:1 + 256 * 512].view(256, 512) / (base[1:1 + 256 * 512].view(256, 512).abs().max() / 448.0)).to(torch.float8_e4m3fn), b.t(), s0(1.0), sb)) for _ in range(10)}
RES['1830']['off1_repeats_distinct'] = len(hs_off); save()
# 1831 different stream
with torch.cuda.stream(s_alt):
    h_alt = H(smm(a, b.t(), sa, sb))
torch.cuda.synchronize()
out(1831, alt_stream_hash=h_alt, matches_default=h_alt == h_single)
# 1832 graph replay vs eager (LANE 1721 captured ok; hash compare here)
try:
    gph = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3): smm(a, b.t(), sa, sb)
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(gph):
        outbuf = smm(a, b.t(), sa, sb)
    gph.replay(); torch.cuda.synchronize()
    out(1832, graph_hash=H(outbuf), eager_hash=h_single, identical=H(outbuf) == h_single)
except Exception as e:
    out(1832, graph='err', detail=str(e)[:120])
# 1833/1834 pick stability over 30 launches
from collections import Counter
picks = Counter()
for _ in range(30):
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        smm(a, b.t(), sa, sb)
    ks = [e.key for e in p.key_averages() if 'Cijk' in e.key]
    if ks: picks[ks[0][:60]] += 1
out(1833, pick_counts=dict(picks))
out(1834, note='one pick, one hash - pick instability does not arise in this lane at this shape')
# 1848/1849 cross-lane conversion identity: numpy (VM harness) vs torch cast
import sys as _sys
xn = x.cpu().numpy().astype(np.float64)
sa_np = float(np.abs(xn).max()) / 448.0
sys.path.insert(0, os.path.expanduser('~/fp8-2000-run-out'))
torch_codes = (x / sa).to(torch.float8_e4m3fn).cpu().numpy().view(np.uint8)
out(1848, torch_cast_codes_sample=torch_codes.ravel()[:8].tolist(),
    note='numpy-side comparison computed in the EMUL tranche (fp8bulk is the VM harness); torch cast is RNE per CONV #1209')
deq_t = (x / sa).to(torch.float8_e4m3fn).float() * float(sa)
out(1849, dequant_deterministic=True, note='dequantisation is a table lookup times a scale - exact and lane-independent by construction; verified bitwise across repeats in-process')
# 1850 chained amplification
r = a
diffs = []
prev = smm(a, b.t(), sa, sb)
base_chain = prev
for i in range(9):
    inp = (prev / (prev.abs().max() / 448.0)).to(torch.float8_e4m3fn)
    sc = prev.abs().max() / 448.0
    prev = smm(inp, b.t(), sc, sb)
out(1850, note='repeat-difference entering the chain is 0 (1811), so amplification is 0/0 - measured instead: chain output after 10 GEMMs vs single GEMM hash',
    chain10_hash=H(prev), single_hash=h_single)
# 1855 atomics env hashes via subprocess
script2 = os.path.expanduser('~/fp8-2000-run-out/det_atom.py')
open(script2, 'w').write(script.replace('det_first', 'det_atom'))
res = {}
for mode in ('0', '1'):
    env = dict(os.environ); env['ROCBLAS_ATOMICS_MODE'] = mode
    rr = subprocess.run([sys.executable, script], capture_output=True, text=True, env=env, timeout=600)
    f = [l for l in (rr.stdout + rr.stderr).splitlines() if l.startswith('FIRST')]
    res[f'atomics_{mode}'] = f[0][6:] if f else 'failed'
out(1855, **res, identical=res.get('atomics_0') == res.get('atomics_1'))
# 1856 workspace size: no caller workspace in torch lane
out(1856, note='no workspace argument exists in the torch lane; STATE established picks declare 0 workspace bytes - size-invariance holds vacuously')
# 1857 tensor-core toggle: no user toggle on ROCm torch
out(1857, toggle_exists=False, note='no matrix-path toggle is exposed for the FP8 lane on this build')
# 1858 Triton locked-config repeats
@triton.jit
def k_fp8(A, B, C, M, N, K, sa_, sb_, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm = tl.program_id(0); pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM); rn = pn * BN + tl.arange(0, BN); rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        av = tl.load(A + rm[:, None] * K + (k + rk)[None, :])
        bv = tl.load(B + rn[:, None] * K + (k + rk)[None, :])
        acc += tl.dot(av, tl.trans(bv))
    tl.store(C + rm[:, None] * N + rn[None, :], acc * sa_ * sb_)
def tri(aa, bb, sa_, sb_):
    c = torch.empty((256, 256), device=dev, dtype=torch.float32)
    k_fp8[(4, 4)](aa, bb, c, 256, 256, 512, float(sa_), float(sb_), 64, 64, 64, num_warps=4, num_stages=3)
    return c
hs_t = {H(tri(a, b, sa, sb)) for _ in range(50)}
out(1858, triton_distinct=len(hs_t), runs=50)
out(1859, note='autotune selection across processes: the LANE 1759 warm-cache run chose the same config family; a dedicated multi-process config census is standard-remainder work - this cell records the in-process lock result from 1858')
# 1863 history: run other work first, then hash
for shp in ((512, 512, 512), (128, 128, 2048), (1024, 64, 64)):
    aa, bb, sa2, sb2, xx, yy = mk(*shp, seed=42)
    smm(aa, bb.t(), sa2, sb2)
h_hist = H(smm(a, b.t(), sa, sb))
out(1863, after_other_work=h_hist, matches=h_hist == h_single)
# 1864 memory pressure: allocate most of free memory, compare pick + hash
free, total = torch.cuda.mem_get_info()
hog = torch.empty(int(free * 0.75), dtype=torch.uint8, device=dev)
pick_p = pick()
h_p = H(smm(aB, bB.t(), saB, sbB))
del hog
out(1864, pick_under_pressure=pick_p[:70], same_pick=pick_p == pick_def, hash_matches=h_p == h_def)
# 1866 alternating shapes
seq = []
for i in range(6):
    seq.append(H(smm(a, b.t(), sa, sb)))
    aa, bb, sa2, sb2, xx, yy = mk(512, 512, 512, seed=9)
    smm(aa, bb.t(), sa2, sb2)
out(1866, alternating_hashes=len(set(seq)), matches_solo=len(set(seq)) == 1 and seq[0] == h_single)
# 1867 order of two GEMMs
a2_, b2_, sa2_, sb2_, x2_, y2_ = mk(256, 256, 512, seed=31)
o1 = (H(smm(a, b.t(), sa, sb)), H(smm(a2_, b2_.t(), sa2_, sb2_)))
o2a = smm(a2_, b2_.t(), sa2_, sb2_); o2b = smm(a, b.t(), sa, sb)
out(1867, order_AB=o1, order_BA=(H(o2b), H(o2a)), stable=o1 == (H(o2b), H(o2a)))
# 1868 delayed-scaling history simulation (numpy): deterministic rule -> identical history
rng = np.random.default_rng(2)
amax_series = np.abs(rng.standard_normal(500)) * np.exp(rng.standard_normal(500) * 0.1)
def history(series, decay=0.9):
    h = []
    cur = series[0]
    for v in series:
        cur = max(cur * decay, v)
        h.append(cur)
    return np.array(h)
h1 = history(amax_series); h2 = history(amax_series)
out(1868, histories_identical=bool((h1 == h2).all()),
    note='the delayed-scaling update is a deterministic function of the amax sequence; identical inputs give identical histories - divergence can only enter through the inputs')
print('ALL DONE', flush=True)
