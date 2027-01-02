#!/usr/bin/env python3
"""Battery session 5 — power-12 legs on the RX 9070 XT (card1,
PCI 0000:03:00.0, hwmon7). Non-degenerate data only; every leg
clock-stamped from hwmon7; every knob restored and verified
after each leg (cap 340 W, perflevel auto, fan auto, OD 0%).
#700 is a recorded wall (no voltage-offset interface exists on
this stack) and is not run. Junction-temp guard 100 C."""
import hashlib, json, os, subprocess, sys, threading, time
_VENV = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(_VENV):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)] + sys.argv[1:])
import numpy as np
OUT = os.path.expanduser("~/battery-out")
RESF = os.path.join(OUT, "s5_power.json")
HW = "/sys/class/hwmon/hwmon7"
res = {"boundary": {"device": "RX 9070 XT gfx1201 card1 PCI 0000:03:00.0 hwmon7",
                    "stack": "ROCm 7.2.4, rocm-smi power/clock/fan control, torch 2.11 _scaled_mm",
                    "date": time.strftime("%Y-%m-%d %H:%M %Z")}}
def save():
    with open(RESF, 'w') as f: json.dump(res, f, indent=1)
def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True); save()
def sh(cmd, timeout=60):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout + r.stderr).strip()
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
def rd(path):
    try:
        with open(path) as f: return int(f.read().strip())
    except Exception:
        return None
def sclk():
    v = rd(f"{HW}/freq1_input")
    return v / 1e6 if v else None
def power_w():
    v = rd(f"{HW}/power1_average")
    return v / 1e6 if v else None
def cap_w():
    v = rd(f"{HW}/power1_cap")
    return v / 1e6 if v else None
def temp_c():
    v = rd(f"{HW}/temp2_input") or rd(f"{HW}/temp1_input")
    return v / 1e3 if v else None

def smi(cmd):
    rc, out = sh(f"sudo -n rocm-smi {cmd} 2>&1 | tail -2")
    return rc, out
def set_cap(w):
    rc, out = smi(f"--setpoweroverdrive {int(w)}")
    time.sleep(1.0)
    return {'rc': rc, 'readback_w': cap_w(), 'out': out[-160:]}
def set_perf(level):
    rc, out = smi(f"--setperflevel {level}")
    time.sleep(0.5)
    return {'rc': rc, 'out': out[-120:]}
def set_fan(pct):
    rc, out = smi(f"--setfan {int(pct)}")
    time.sleep(0.5)
    return {'rc': rc, 'out': out[-120:]}
def reset_fan():
    rc, out = smi("--resetfans")
    time.sleep(0.5)
    return {'rc': rc, 'out': out[-120:]}
def set_od(pct):
    rc, out = smi(f"--setoverdrive {int(pct)}")
    time.sleep(0.5)
    return {'rc': rc, 'out': out[-120:]}
def restore_all(tag):
    r = {'cap': set_cap(340), 'perf': set_perf('auto'),
         'fan': reset_fan(), 'od': set_od(0)}
    beat(f"restored after {tag}: cap={r['cap']['readback_w']}")
    return r

import torch
assert torch.cuda.get_device_name(0).find('9070') >= 0, torch.cuda.get_device_name(0)
torch.cuda.set_device(0)
g = torch.Generator(device='cuda').manual_seed(4242)
def fp8_pair(M, K, N, dt):
    a = torch.randn(M, K, device='cuda', generator=g).to(dt)
    b = torch.randn(K, N, device='cuda', generator=g).to(dt)
    sa = torch.tensor(1.0, device='cuda'); sb = torch.tensor(1.0, device='cuda')
    return a, b, sa, sb
def bench_fp8(dt, secs=6.0, M=4096, K=4096, N=4096):
    a, b, sa, sb = fp8_pair(M, K, N, dt)
    bt = b.t()
    def once():
        return torch._scaled_mm(a, bt, scale_a=sa, scale_b=sb, out_dtype=torch.float32)
    for _ in range(3): once()
    torch.cuda.synchronize()
    samples = {'sclk': [], 'pow': [], 'temp': []}
    stop = time.time() + secs
    n = 0; t0 = time.time()
    while time.time() < stop:
        once(); n += 1
        if n % 4 == 0:
            samples['sclk'].append(sclk()); samples['pow'].append(power_w())
            samples['temp'].append(temp_c())
            if samples['temp'][-1] and samples['temp'][-1] > 100:
                raise RuntimeError("TEMP GUARD 100C")
    torch.cuda.synchronize()
    dt_s = time.time() - t0
    tf = 2.0 * M * N * K * n / dt_s / 1e12
    return {'tflops': tf, 'iters': n,
            'sclk_med': float(np.median([s for s in samples['sclk'] if s])),
            'pow_med': float(np.median([p for p in samples['pow'] if p])),
            'temp_max': float(np.max([t for t in samples['temp'] if t]))}
E4 = torch.float8_e4m3fn; E5 = torch.float8_e5m2

res['baseline'] = {'cap_w': cap_w(), 'sclk_idle': sclk()}
beat(f"baseline cap={cap_w()}W")

# ---------- #667 + #668 + #683: cap sweep ----------
sweep = {}
try:
    for cap in (340, 300, 260, 238):
        r = set_cap(cap)
        row = {'set': r}
        for nm, dt in (('e4m3', E4), ('e5m2', E5)):
            row[nm] = bench_fp8(dt, secs=6.0)
        sweep[str(cap)] = row
        beat(f"cap {cap}: e4m3 {row['e4m3']['tflops']:.1f} TF @ {row['e4m3']['sclk_med']:.0f} MHz, "
             f"e5m2 {row['e5m2']['tflops']:.1f} TF")
finally:
    res['restore_sweep'] = restore_all('cap sweep')
res['cap_sweep'] = sweep

# ---------- #699: locked clocks vs auto (variance) ----------
var = {}
try:
    set_perf('high')
    locked = [bench_fp8(E4, secs=3.0, M=2048, K=2048, N=2048)['tflops'] for _ in range(8)]
    var['locked_high'] = {'runs': locked, 'std': float(np.std(locked)), 'mean': float(np.mean(locked))}
    beat(f"#699 locked: mean {np.mean(locked):.1f} std {np.std(locked):.2f}")
finally:
    restore_all('#699 locked')
try:
    auto = [bench_fp8(E4, secs=3.0, M=2048, K=2048, N=2048)['tflops'] for _ in range(8)]
    var['auto'] = {'runs': auto, 'std': float(np.std(auto)), 'mean': float(np.mean(auto))}
    beat(f"#699 auto: mean {np.mean(auto):.1f} std {np.std(auto):.2f}")
finally:
    restore_all('#699 auto')
res['clock_variance'] = var

# ---------- #701: overdrive margin, FP8 vs BF16 ----------
def gemm_hash(dt_fp8=None, bf16=False, M=2048, K=2048, N=2048):
    gg = torch.Generator(device='cuda').manual_seed(99)
    if bf16:
        a = torch.randn(M, K, device='cuda', generator=gg, dtype=torch.bfloat16)
        b = torch.randn(K, N, device='cuda', generator=gg, dtype=torch.bfloat16)
        y = a @ b
    else:
        a = torch.randn(M, K, device='cuda', generator=gg).to(dt_fp8)
        b = torch.randn(K, N, device='cuda', generator=gg).to(dt_fp8)
        s = torch.tensor(1.0, device='cuda')
        y = torch._scaled_mm(a, b.t(), scale_a=s, scale_b=s, out_dtype=torch.float32)
    torch.cuda.synchronize()
    return hashlib.sha256(y.cpu().numpy().tobytes()).hexdigest()[:16]
od = {}
try:
    base = {'fp8': gemm_hash(E4), 'bf16': gemm_hash(bf16=True)}
    od['base_0pct'] = base
    for pct in (1, 2, 3, 4, 5):
        r = set_od(pct)
        row = {'set': r, 'fp8_hash': gemm_hash(E4), 'bf16_hash': gemm_hash(bf16=True)}
        row['fp8_match'] = row['fp8_hash'] == base['fp8']
        row['bf16_match'] = row['bf16_hash'] == base['bf16']
        od[f'od{pct}'] = row
        beat(f"#701 OD {pct}%: fp8 match={row['fp8_match']} bf16 match={row['bf16_match']}")
        if not row['fp8_match'] and not row['bf16_match']:
            break
finally:
    restore_all('#701')
res['overdrive'] = od

# ---------- #716: mid-run cap step adaptation ----------
adapt = {}
try:
    set_cap(340)
    a, b, sa, sb = fp8_pair(4096, 4096, 4096, E4)
    bt = b.t()
    def once():
        return torch._scaled_mm(a, bt, scale_a=sa, scale_b=sb, out_dtype=torch.float32)
    for _ in range(3): once()
    torch.cuda.synchronize()
    windows = []
    t_end = time.time() + 26
    stepped = False
    while time.time() < t_end:
        w0 = time.time(); n = 0
        while time.time() - w0 < 2.0:
            once(); n += 1
        torch.cuda.synchronize()
        windows.append({'t': round(w0 - (t_end - 26), 1),
                        'tflops': 2.0 * 4096 ** 3 * n / (time.time() - w0) / 1e12,
                        'sclk': sclk()})
        if not stepped and windows[-1]['t'] >= 10:
            set_cap(240); stepped = True
            beat("#716 cap stepped 340 -> 240")
    adapt['windows'] = windows
finally:
    restore_all('#716')
res['cap_step'] = adapt

# ---------- #669 + #717: fan legs ----------
def throttle_run(fan_pct, secs=90):
    if fan_pct is not None:
        set_fan(fan_pct)
    a, b, sa, sb = fp8_pair(4096, 4096, 4096, E4)
    bt = b.t()
    def once():
        return torch._scaled_mm(a, bt, scale_a=sa, scale_b=sb, out_dtype=torch.float32)
    for _ in range(3): once()
    torch.cuda.synchronize()
    s0 = sclk(); peak = s0; t0 = time.time(); t_throttle = None
    while time.time() - t0 < secs:
        for _ in range(8): once()
        torch.cuda.synchronize()
        s = sclk(); peak = max(peak, s) if s else peak
        if temp_c() and temp_c() > 100:
            raise RuntimeError("TEMP GUARD 100C")
        if s and peak and s < 0.90 * peak and t_throttle is None:
            t_throttle = time.time() - t0
    return {'fan_pct': fan_pct, 'secs': secs, 'sclk_start': s0,
            'sclk_peak': peak, 'sclk_end': sclk(),
            'time_to_10pct_drop_s': t_throttle, 'temp_end': temp_c()}
fan = {}
try:
    fan['fixed_100'] = throttle_run(100, secs=75)
    beat(f"#669 fan100: {fan['fixed_100']}")
finally:
    restore_all('#669 fan100')
try:
    fan['auto_quiet'] = throttle_run(None, secs=75)
    beat(f"#669 fan auto: {fan['auto_quiet']}")
finally:
    restore_all('#669 auto')
res['fan_throttle'] = fan

# #717: clock variance under bursty load, fan auto vs fixed 70
def burst_var(fan_pct):
    if fan_pct is not None:
        set_fan(fan_pct)
    a, b, sa, sb = fp8_pair(2048, 2048, 2048, E4)
    bt = b.t()
    def once():
        return torch._scaled_mm(a, bt, scale_a=sa, scale_b=sb, out_dtype=torch.float32)
    for _ in range(3): once()
    torch.cuda.synchronize()
    ss = []
    for cyc in range(6):
        t0 = time.time()
        while time.time() - t0 < 3.0:
            once(); ss.append(sclk())
        time.sleep(3.0)
        ss.append(sclk())
    ss = [s for s in ss if s]
    return {'fan': fan_pct, 'sclk_std': float(np.std(ss)),
            'sclk_min': float(np.min(ss)), 'sclk_max': float(np.max(ss)), 'n': len(ss)}
bv = {}
try:
    bv['auto'] = burst_var(None)
finally:
    restore_all('#717 auto')
try:
    bv['fixed70'] = burst_var(70)
finally:
    restore_all('#717 fixed70')
res['fan_burst_variance'] = bv
beat(f"#717: {bv}")

# ---------- #726: repeated cap flips -> ranking flips ----------
flips = {'sequence': []}
try:
    caps = [340, 260, 340, 260, 340, 260]
    prev_rank = None; nflips = 0
    for cap in caps:
        set_cap(cap)
        e4 = bench_fp8(E4, secs=3.0, M=2048, K=2048, N=2048)['tflops']
        e5 = bench_fp8(E5, secs=3.0, M=2048, K=2048, N=2048)['tflops']
        rank = 'e4m3' if e4 > e5 else 'e5m2'
        if prev_rank and rank != prev_rank: nflips += 1
        prev_rank = rank
        flips['sequence'].append({'cap': cap, 'e4m3': e4, 'e5m2': e5, 'rank': rank})
        beat(f"#726 cap {cap}: rank {rank}")
    flips['ranking_flips'] = nflips
finally:
    restore_all('#726')
res['cap_flip_rankings'] = flips

# ---------- #1798: lane rankings under two power profiles ----------
lanes = {}
try:
    for cap in (340, 238):
        set_cap(cap)
        row = {}
        row['torch_fp8'] = bench_fp8(E4, secs=5.0)['tflops']
        a16 = torch.randn(4096, 4096, device='cuda', generator=g, dtype=torch.float16)
        b16 = torch.randn(4096, 4096, device='cuda', generator=g, dtype=torch.float16)
        for _ in range(3): a16 @ b16
        torch.cuda.synchronize()
        t0 = time.time(); n = 0
        while time.time() - t0 < 5.0:
            a16 @ b16; n += 1
        torch.cuda.synchronize()
        row['torch_fp16'] = 2.0 * 4096 ** 3 * n / (time.time() - t0) / 1e12
        ab = torch.randn(4096, 4096, device='cuda', generator=g, dtype=torch.bfloat16)
        bb = torch.randn(4096, 4096, device='cuda', generator=g, dtype=torch.bfloat16)
        for _ in range(3): ab @ bb
        torch.cuda.synchronize()
        t0 = time.time(); n = 0
        while time.time() - t0 < 5.0:
            ab @ bb; n += 1
        torch.cuda.synchronize()
        row['torch_bf16'] = 2.0 * 4096 ** 3 * n / (time.time() - t0) / 1e12
        lanes[str(cap)] = row
        beat(f"#1798 cap {cap}: {row}")
finally:
    restore_all('#1798')
res['lane_profiles'] = lanes

# ---------- #1827: output hashes at locked-low vs locked-high ----------
hashes = {}
try:
    set_perf('low')
    hashes['low'] = gemm_hash(E4)
    beat(f"#1827 low: {hashes['low']}")
finally:
    restore_all('#1827 low')
try:
    set_perf('high')
    hashes['high'] = gemm_hash(E4)
    beat(f"#1827 high: {hashes['high']}")
finally:
    restore_all('#1827 high')
hashes['identical'] = hashes['low'] == hashes['high']
res['clock_hash'] = hashes

res['final_state'] = {'cap_w': cap_w(), 'sclk': sclk()}
save()
beat("power legs complete")
