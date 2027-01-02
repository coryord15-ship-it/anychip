#!/usr/bin/env python3
"""FP8-2000 session 7, env_thermal2: corrected under-load sampling.
A sampler thread reads rocm-smi every 2 s WITHOUT synchronising the
GPU, while the main thread keeps the GEMM queue saturated.
Arms: FP8 e4m3, BF16 (240 s each). Checkpointed to
~/fp8-2000-run-out/env_thermal2.json."""
import json, os, re, subprocess, sys, threading, time
VP = os.path.expanduser('~/torch211-venv')
if os.path.realpath(sys.prefix) != os.path.realpath(VP):
    os.execv(os.path.join(VP, 'bin', 'python'), [os.path.join(VP, 'bin', 'python')] + sys.argv)
import torch
t0 = time.time()
OUTD = os.path.expanduser('~/fp8-2000-run-out'); os.makedirs(OUTD, exist_ok=True)
OUT = f'{OUTD}/env_thermal2.json'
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

def smi_sample():
    out = {'t': round(time.time() - t0, 1)}
    try:
        txt = subprocess.run(['rocm-smi', '--showtemp', '--showclocks', '--showpower'],
                             capture_output=True, text=True, timeout=15).stdout
        for key, pat in (('edge_c', r'Temperature \(Sensor edge\) \(C\): ([\d.]+)'),
                         ('junction_c', r'Temperature \(Sensor junction\) \(C\): ([\d.]+)'),
                         ('mem_c', r'Temperature \(Sensor memory\) \(C\): ([\d.]+)'),
                         ('power_w', r'Average Graphics Package Power \(W\): ([\d.]+)')):
            m = re.search(pat, txt)
            if m: out[key] = float(m.group(1))
        for name in ('sclk', 'mclk'):
            m = re.search(r'GPU\[0\][^\n]*' + name + r' clock level: [^\n]*?\((\d+)Mhz\)', txt)
            if m: out[name + '_mhz'] = int(m.group(1))
    except Exception as ex:
        out['smi_error'] = str(ex)[:80]
    return out

def ras_counts():
    try:
        txt = subprocess.run(['rocm-smi', '--showrasinfo'], capture_output=True, text=True, timeout=20)
        full = txt.stdout + txt.stderr
        hits = [x.strip()[:120] for x in full.splitlines() if 'orrectable' in x or 'RAS' in x][:12]
        return {'rc': txt.returncode, 'lines': hits}
    except Exception as ex:
        return {'error': str(ex)[:80]}

def mk(M, N, K, seed=1):
    g = torch.Generator(device=dev).manual_seed(seed)
    a = (torch.randn(M, K, generator=g, device=dev) * 0.5).to(E4).contiguous()
    b = (torch.randn(N, K, generator=g, device=dev) * 0.5).to(E4).contiguous()
    return a, b, torch.tensor([0.05], device=dev), torch.tensor([0.05], device=dev)
def smm(a, b, sa, sb):
    return torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32)

def soak(tag, work, seconds=240):
    samples = []
    counts = []
    stop = threading.Event()
    def sampler():
        while not stop.is_set():
            samples.append(smi_sample())
            counts.append(counter[0])
            time.sleep(2)
    counter = [0]
    th = threading.Thread(target=sampler, daemon=True); th.start()
    t_end = time.time() + seconds
    last_prog = 0
    while time.time() < t_end:
        for _ in range(50):
            work(); counter[0] += 1
        if time.time() - last_prog > 30:
            last_prog = time.time()
            s = samples[-1] if samples else {}
            prog(f"{tag} n={counter[0]} last_sample={s}")
    stop.set(); th.join(timeout=20)
    torch.cuda.synchronize()
    return {'samples': samples, 'counts': counts, 'total_calls': counter[0]}

if not done('ras_pre'):
    R['ras_pre'] = ras_counts(); prog(f"ras_pre: {R['ras_pre']}")

if not done('soak_e4m3'):
    a, b, sa, sb = mk(2048, 2048, 4096, seed=43)
    R['soak_e4m3'] = soak('e4m3', lambda: smm(a, b, sa, sb))
    s = R['soak_e4m3']['samples']
    prog(f"e4m3 done: {len(s)} samples, last={s[-1] if s else None}")
    del a, b; torch.cuda.empty_cache()

if not done('soak_bf16'):
    x = torch.randn(2048, 4096, device=dev, dtype=torch.bfloat16)
    w = torch.randn(4096, 2048, device=dev, dtype=torch.bfloat16)
    R['soak_bf16'] = soak('bf16', lambda: x @ w)
    s = R['soak_bf16']['samples']
    prog(f"bf16 done: {len(s)} samples, last={s[-1] if s else None}")

if not done('ras_post'):
    R['ras_post'] = ras_counts(); prog(f"ras_post: {R['ras_post']}")

prog('env_thermal2 COMPLETE')
