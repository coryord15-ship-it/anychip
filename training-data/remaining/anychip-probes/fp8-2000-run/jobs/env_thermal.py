#!/usr/bin/env python3
"""FP8-2000 session 7, env_thermal: sustained-load soaks (e4m3 / e5m2 /
bf16), rocm-smi traces, pick probes, error cells. Measurement only - no
clock/power/fan changes. Checkpointed to
~/fp8-2000-run-out/env_thermal.json."""
import os, sys
VP = os.path.expanduser('~/torch211-venv')
if os.path.realpath(sys.prefix) != os.path.realpath(VP):
    os.execv(os.path.join(VP, 'bin', 'python'), [os.path.join(VP, 'bin', 'python')] + sys.argv)
import json, re, subprocess, time
import torch
t0 = time.time()
OUTD = os.path.expanduser('~/fp8-2000-run-out'); os.makedirs(OUTD, exist_ok=True)
OUT = f'{OUTD}/env_thermal.json'
R = {}
if os.path.exists(OUT):
    try: R = json.load(open(OUT))
    except Exception: R = {}
def prog(m):
    print(f'[{time.time()-t0:7.1f}s] {m}', flush=True)
    try: json.dump(R, open(OUT, 'w'), indent=1)
    except Exception: pass
def done(k): return k in R
dev = 'cuda'; E4 = torch.float8_e4m3fn; E5 = torch.float8_e5m2
FB = '~/fp8-hammer/fp8bench'
prog(f'torch {torch.__version__}')

def smi():
    """One rocm-smi sample: temps, clocks, power for GPU 0."""
    out = {'t': round(time.time() - t0, 1)}
    try:
        txt = subprocess.run(['rocm-smi', '--showtemp', '--showclocks', '--showpower'],
                             capture_output=True, text=True, timeout=20).stdout
        m = re.search(r'Temperature \(Sensor edge\) \(C\): ([\d.]+)', txt)
        if m: out['edge_c'] = float(m.group(1))
        m = re.search(r'Temperature \(Sensor junction\) \(C\): ([\d.]+)', txt)
        if m: out['junction_c'] = float(m.group(1))
        m = re.search(r'Temperature \(Sensor memory\) \(C\): ([\d.]+)', txt)
        if m: out['mem_c'] = float(m.group(1))
        m = re.search(r'Average Graphics Package Power \(W\): ([\d.]+)', txt)
        if m: out['power_w'] = float(m.group(1))
        # current clock levels: lines like "GPU[0]\t\t: sclk clock level: 1: (1077Mhz)"
        for name in ('sclk', 'mclk'):
            m = re.search(r'GPU\[0\]\s*: ' + name + r' clock level: \d+: \((\d+)Mhz\)', txt)
            if m: out[name + '_mhz'] = int(m.group(1))
    except Exception as ex:
        out['smi_error'] = str(ex)[:100]
    return out

def cpu_temp():
    try:
        for root in ('/sys/class/hwmon',):
            for d in sorted(os.listdir(root)):
                p = os.path.join(root, d)
                try: name = open(os.path.join(p, 'name')).read().strip()
                except Exception: continue
                if 'coretemp' in name or 'k10temp' in name:
                    vals = []
                    for f in sorted(os.listdir(p)):
                        if f.startswith('temp') and f.endswith('_input'):
                            vals.append(int(open(os.path.join(p, f)).read().strip()) / 1000)
                    if vals: return {'sensor': name, 'max_c': max(vals)}
        return {'sensor': None}
    except Exception as ex:
        return {'error': str(ex)[:80]}

def ras():
    try:
        txt = subprocess.run(['rocm-smi', '--showrasinfo'], capture_output=True, text=True, timeout=20)
        return {'rc': txt.returncode, 'out_tail': (txt.stdout + txt.stderr).strip()[-300:]}
    except Exception as ex:
        return {'error': str(ex)[:100]}

def mk(M, N, K, seed=1, fmt=E4):
    g = torch.Generator(device=dev).manual_seed(seed)
    a = (torch.randn(M, K, generator=g, device=dev) * 0.5).to(fmt).contiguous()
    b = (torch.randn(N, K, generator=g, device=dev) * 0.5).to(fmt).contiguous()
    return a, b, torch.tensor([0.05], device=dev), torch.tensor([0.05], device=dev)
def smm(a, b, sa, sb):
    return torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32)

def pickidx(shape=(512, 512, 512)):
    r = subprocess.run([FB, 'pickidx', 'e4m3', 'TN'] + [str(x) for x in shape],
                       capture_output=True, text=True, timeout=300)
    for line in r.stdout.splitlines():
        if line.strip().startswith('{'):
            try:
                j = json.loads(line)
                if j.get('mode') == 'pickidx': return j.get('pick_index')
            except Exception: pass
    return None

def err_cell(a, b, sa, sb, ref):
    o = smm(a, b, sa, sb); torch.cuda.synchronize()
    return {'bitwise': bool(torch.equal(o, ref)),
            'rel': float(((o - ref).norm() / ref.norm()).item())}

SOAK_S = 360

def soak(tag, make_work, errprobe=None):
    """Bursts of 100 enqueued calls keep the GPU saturated with a bounded
    queue; smi sampled every ~5 s of wall time after a sync."""
    samples = []
    picks = []
    t_end = time.time() + SOAK_S
    n = 0
    last_sample = 0.0
    last_pick = -100.0
    while time.time() < t_end:
        for _ in range(100):
            make_work(); n += 1
        now = time.time() - t0
        if now - last_sample >= 5.0:
            last_sample = now
            torch.cuda.synchronize()
            s = smi(); s['n_calls'] = n; samples.append(s)
            if now - last_pick > 60:
                last_pick = now
                p = pickidx(); picks.append({'t': s['t'], 'pick': p})
            prog(f"{tag} t={s['t']}s n={n} edge={s.get('edge_c')} jn={s.get('junction_c')} sclk={s.get('sclk_mhz')} pwr={s.get('power_w')}")
    torch.cuda.synchronize()
    return {'samples': samples, 'picks': picks, 'total_calls': n}

if not done('pre'):
    a, b, sa, sb = mk(512, 512, 512, seed=42)
    ref = smm(a, b, sa, sb); torch.cuda.synchronize()
    R['pre'] = {'smi': smi(), 'cpu': cpu_temp(), 'ras': ras(), 'pick_cold': pickidx(),
                'err_cold': err_cell(a, b, sa, sb, ref)}
    # operands that will sit in VRAM through the soaks (#687)
    R['pre']['vram_operands_note'] = 'a/b from seed 42 held in variables va/vb for the whole job'
    prog(f"pre: {R['pre']['smi']} pick={R['pre']['pick_cold']}")
    va, vb, vsa, vsb = a, b, sa, sb
    vref = ref
else:
    va, vb, vsa, vsb = mk(512, 512, 512, seed=42)
    vref = smm(va, vb, vsa, vsb); torch.cuda.synchronize()

# ---------- arm A: FP8 e4m3 max-effort ----------
if not done('soak_e4m3'):
    a, b, sa, sb = mk(2048, 2048, 4096, seed=43)
    refA = smm(a, b, sa, sb); torch.cuda.synchronize()
    err_start = err_cell(a, b, sa, sb, refA)
    res = soak('e4m3', lambda: smm(a, b, sa, sb))
    res['err_ramp'] = err_start
    res['err_end'] = err_cell(a, b, sa, sb, refA)
    res['smi_end'] = smi()
    R['soak_e4m3'] = res; prog('soak_e4m3 done')
    # FP8 probe right after FP8 soak (baseline for #724)
    pa, pb, psa, psb = mk(1024, 1024, 1024, seed=44)
    ts = []
    for _ in range(7):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(); smm(pa, pb, psa, psb); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
    ts.sort(); R['probe_after_fp8_soak_ms'] = ts[len(ts)//2]
    prog(f"probe after FP8 soak: {R['probe_after_fp8_soak_ms']}")

# ---------- arm B: FP8 e5m2 max-effort ----------
if not done('soak_e5m2'):
    a, b, sa, sb = mk(2048, 2048, 4096, seed=45, fmt=E5)
    res = soak('e5m2', lambda: smm(a, b, sa, sb))
    res['smi_end'] = smi()
    R['soak_e5m2'] = res; prog('soak_e5m2 done')

# ---------- arm C: BF16 max-effort ----------
if not done('soak_bf16'):
    x = torch.randn(2048, 4096, device=dev, dtype=torch.bfloat16)
    w = torch.randn(4096, 2048, device=dev, dtype=torch.bfloat16)
    res = soak('bf16', lambda: x @ w)
    res['smi_end'] = smi()
    R['soak_bf16'] = res; prog('soak_bf16 done')
    # FP8 probe right after BF16 soak (#724)
    pa, pb, psa, psb = mk(1024, 1024, 1024, seed=44)
    ts = []
    for _ in range(7):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(); smm(pa, pb, psa, psb); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
    ts.sort(); R['probe_after_bf16_soak_ms'] = ts[len(ts)//2]
    prog(f"probe after BF16 soak: {R['probe_after_bf16_soak_ms']}")

if not done('post'):
    R['post'] = {'smi': smi(), 'cpu': cpu_temp(), 'ras': ras(), 'pick_hot': pickidx(),
                 'err_vram_operands_after_soaks': err_cell(va, vb, vsa, vsb, vref)}
    prog(f"post: {R['post']['smi']} pick_hot={R['post']['pick_hot']} vram_err={R['post']['err_vram_operands_after_soaks']}")

prog('env_thermal COMPLETE')
