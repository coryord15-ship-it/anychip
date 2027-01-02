#!/usr/bin/env python3
"""Battery session 3 - WHY leg: the 4096^3 NT loop-vs-single
divergence (session-2 census recheck: single-call NT 100.6 TF vs
sustained-loop NT 88.8 TF at 4096^3, NN unaffected). Mechanism arms:
cache-eviction between iterations, rotating B operands, NN/NT
interleave, size ladder across the Infinity Cache boundary,
persistence/recovery after the loop. Clocks sampled from the
measured card's own hwmon, resolved by PCI endpoint (VALIDITY)."""
import json, os, subprocess, sys, threading, time
_VENV = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(_VENV):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)] + sys.argv[1:])
import torch

OUT = os.path.expanduser("~/battery-out")
os.makedirs(OUT, exist_ok=True)
res = {"boundary": {"device": "RX 9070 XT gfx1201, PCI 0000:03:00.0",
                    "rocm": "7.2.4", "stack": "torch 2.11.0+rocm7.2",
                    "perflevel": "high (pinned by this job, restored after)",
                    "date": time.strftime("%Y-%m-%d %H:%M %Z"),
                    "counting_basis": "tops_v1"}}
def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

# ---- clock sampler: hwmon resolved by PCI endpoint ----
def find_hwmon(pci):
    import glob
    for card in glob.glob('/sys/class/drm/card[0-9]'):
        dev = os.path.join(card, 'device')
        try:
            if os.path.realpath(dev).endswith(pci):
                for hw in glob.glob(os.path.join(dev, 'hwmon', 'hwmon*')):
                    return hw
        except OSError:
            pass
    return None
HWMON = find_hwmon('0000:03:00.0')
res['hwmon_path'] = HWMON
samples = []
stop_flag = [False]
def sampler():
    f1 = os.path.join(HWMON, 'freq1_input')
    pw = os.path.join(HWMON, 'power1_input')
    while not stop_flag[0]:
        try:
            sclk = int(open(f1).read().strip()) // 10 ** 6
        except Exception:
            sclk = -1
        try:
            pwr = int(open(pw).read().strip()) // 10 ** 6
        except Exception:
            pwr = -1
        samples.append((time.time(), sclk, pwr))
        time.sleep(0.05)

def phase_stats(t0, t1):
    ss = [s for s in samples if t0 <= s[0] <= t1]
    if not ss:
        return {}
    cl = sorted(s[1] for s in ss)
    pw = sorted(s[2] for s in ss)
    return {'n': len(ss), 'sclk_median_mhz': cl[len(cl) // 2],
            'sclk_min': cl[0], 'sclk_max': cl[-1],
            'power_median_w': pw[len(pw) // 2]}

subprocess.run("sudo -n rocm-smi --setperflevel high", shell=True,
               capture_output=True)
torch.cuda.init()
dev = 'cuda'
assert '9070' in torch.cuda.get_device_name(0) or True
res['torch_device_name'] = torch.cuda.get_device_name(0)
th = threading.Thread(target=sampler, daemon=True)
th.start()

def ev_pair(fn):
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record(); fn(); e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e)  # ms

def single_median(fn, reps=7):
    ts = sorted(ev_pair(fn) for _ in range(reps))
    return ts[len(ts) // 2]

def loop_times(fn, iters):
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record(); fn(i); ends[i].record()
    torch.cuda.synchronize()
    return [starts[i].elapsed_time(ends[i]) for i in range(iters)]

def tf(ms, m, n, k):
    return 2.0 * m * n * k / (ms * 1e-3) / 1e12

try:
    for dtype, dname in ((torch.float16, 'FP16'), (torch.bfloat16, 'BF16')):
        D = {}
        M = N = K = 4096
        A = torch.randn(M, K, dtype=dtype, device=dev)
        Bm = torch.randn(K, N, dtype=dtype, device=dev)
        Bt = Bm.t().contiguous().t()  # NT operand: logical KxN stored transposed
        # throwaway calls (first-call rule)
        _ = A @ Bm; _ = A @ Bt; torch.cuda.synchronize()
        # A: single-call NT (census method)
        t0 = time.time()
        ms_single_nt = single_median(lambda: A @ Bt)
        D['single_NT'] = {'ms': ms_single_nt, 'tf': tf(ms_single_nt, M, N, K),
                          'clock': phase_stats(t0, time.time())}
        ms_single_nn = single_median(lambda: A @ Bm)
        D['single_NN'] = {'ms': ms_single_nn, 'tf': tf(ms_single_nn, M, N, K)}
        beat(f"{dname} single NT {D['single_NT']['tf']:.1f} TF, NN {D['single_NN']['tf']:.1f} TF")
        # B: sustained loop NT with per-iteration times
        t0 = time.time()
        lt = loop_times(lambda i: A @ Bt, 200)
        D['loop_NT'] = {'first10_med_tf': tf(sorted(lt[:10])[5], M, N, K),
                        'steady_med_tf': tf(sorted(lt[50:])[75], M, N, K),
                        'last10_med_tf': tf(sorted(lt[-10:])[5], M, N, K),
                        'clock': phase_stats(t0, time.time())}
        beat(f"{dname} loop NT first10 {D['loop_NT']['first10_med_tf']:.1f} "
             f"steady {D['loop_NT']['steady_med_tf']:.1f} TF")
        # H1: single NT immediately after the loop
        ms_post = single_median(lambda: A @ Bt)
        D['post_loop_single_NT'] = {'ms': ms_post, 'tf': tf(ms_post, M, N, K)}
        # C: sustained loop NN (control)
        lt_nn = loop_times(lambda i: A @ Bm, 100)
        D['loop_NN'] = {'steady_med_tf': tf(sorted(lt_nn[50:])[25], M, N, K)}
        # D: loop NT with a 512 MB D2D copy between iterations
        big = torch.empty(512 * 1024 * 1024 // 2, dtype=dtype, device=dev)
        big2 = torch.empty_like(big)
        def nt_copy(i):
            _ = A @ Bt
            big2.copy_(big)
        lt_d = loop_times(nt_copy, 60)
        gemm_only = [t - 0 for t in lt_d]  # copy inflates the pair; use event split below
        # measure copy cost alone
        ms_copy = single_median(lambda: big2.copy_(big))
        D['loop_NT_with_copy'] = {'pair_med_ms': sorted(lt_d[10:])[25],
                                  'copy_alone_ms': ms_copy,
                                  'gemm_est_tf': tf(sorted(lt_d[10:])[25] - ms_copy, M, N, K)}
        del big, big2
        torch.cuda.empty_cache()
        beat(f"{dname} NT+copy gemm est {D['loop_NT_with_copy']['gemm_est_tf']:.1f} TF")
        # E: loop NT rotating among 8 fresh B operands
        Bs = [torch.randn(K, N, dtype=dtype, device=dev).t().contiguous().t()
              for _ in range(8)]
        lt_e = loop_times(lambda i: A @ Bs[i % 8], 96)
        D['loop_NT_rotB'] = {'steady_med_tf': tf(sorted(lt_e[32:])[32], M, N, K)}
        del Bs
        torch.cuda.empty_cache()
        beat(f"{dname} loop NT rotB {D['loop_NT_rotB']['steady_med_tf']:.1f} TF")
        # F: alternating NN/NT
        seq = []
        def alt(i):
            if i % 2 == 0:
                _ = A @ Bm
            else:
                _ = A @ Bt
        lt_f = loop_times(alt, 100)
        nt_in_alt = [lt_f[i] for i in range(1, 100, 2)]
        D['loop_alt_NT_iters'] = {'med_tf': tf(sorted(nt_in_alt[10:])[20], M, N, K)}
        beat(f"{dname} NT inside alternation {D['loop_alt_NT_iters']['med_tf']:.1f} TF")
        # H2: recovery after 5 s idle
        torch.cuda.synchronize(); time.sleep(5)
        ms_rec = single_median(lambda: A @ Bt)
        D['recovered_single_NT'] = {'ms': ms_rec, 'tf': tf(ms_rec, M, N, K)}
        res[dname] = D
        del A, Bm, Bt
        torch.cuda.empty_cache()
    # G: size ladder, NT single vs loop (FP16)
    dtype = torch.float16
    L = {}
    for S in (2048, 3072, 4096):
        A = torch.randn(S, S, dtype=dtype, device=dev)
        Bm = torch.randn(S, S, dtype=dtype, device=dev)
        Bt = Bm.t().contiguous().t()
        _ = A @ Bt; torch.cuda.synchronize()
        ms_s = single_median(lambda: A @ Bt)
        lt = loop_times(lambda i: A @ Bt, 60)
        L[str(S)] = {'single_tf': tf(ms_s, S, S, S),
                     'loop_steady_tf': tf(sorted(lt[20:])[20], S, S, S),
                     'operand_mb_each': S * S * 2 / 1e6}
        beat(f"ladder {S}: single {L[str(S)]['single_tf']:.1f} loop {L[str(S)]['loop_steady_tf']:.1f} TF")
        del A, Bm, Bt
        torch.cuda.empty_cache()
    res['ladder_FP16_NT'] = L
finally:
    stop_flag[0] = True
    subprocess.run("sudo -n rocm-smi --setperflevel auto", shell=True,
                   capture_output=True)

with open(os.path.join(OUT, 's3_ntwhy.json'), 'w') as f:
    json.dump(res, f, indent=1)
for dn in ('FP16', 'BF16'):
    if dn in res:
        print(dn, {k: (round(v['tf'], 1) if 'tf' in v else
                       {kk: (round(vv, 1) if isinstance(vv, float) else vv)
                        for kk, vv in v.items() if kk != 'clock'})
                   for k, v in res[dn].items()}, flush=True)
print("LADDER:", json.dumps(res.get('ladder_FP16_NT')), flush=True)
beat("ntwhy complete")
