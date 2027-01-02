import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""WHY W31 (mclk domain divergence by format) + W32 (junction gap at
equal watts). Soak arms with an UNSYNCHRONISED sampler thread (the
env_thermal2 lesson): FP8 GEMM / BF16 GEMM / pure copy / shader-ALU
(cache-resident Triton FMA loop, no tensor cores, minimal DRAM)."""
import subprocess, time, json, re, threading
import torch
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
assert '9070' in torch.cuda.get_device_name(0)
OUT = os.path.expanduser('~/fp8-2000-run-out')
res = {}

# find the 9070's rocm-smi index
r = subprocess.run('rocm-smi --showproductname', shell=True, capture_output=True, text=True)
card = None
for m in re.finditer(r'GPU\[(\d+)\][^\n]*\n(?:.*\n)*?\s*Card Series:\s*([^\n]+)', r.stdout):
    if '9070' in m.group(2): card = m.group(1)
if card is None:
    # fallback: parse per-card blocks
    blocks = re.split(r'GPU\[', r.stdout)
    for b in blocks[1:]:
        if '9070' in b: card = b[0]; break
res['smi_card'] = card
hb(f'smi card index: {card}')

samples = []
sampling = threading.Event()
def sampler():
    while not sampling.is_set():
        try:
            rr = subprocess.run(f'rocm-smi -d {card} --showclocks --showpower --showtemp',
                                shell=True, capture_output=True, text=True, timeout=10)
            o = rr.stdout
            def grab(pat):
                m = re.search(pat, o)
                return float(m.group(1)) if m else None
            samples.append({'t': round(time.time() - t0, 1),
                            'mclk_mhz': grab(r'mclk clock level: \d+: \((\d+)Mhz\)'),
                            'sclk_mhz': grab(r'sclk clock level: \d+: \((\d+)Mhz\)'),
                            'power_w': grab(r'Average Graphics Package Power \(W\): ([\d.]+)'),
                            'junc_c': grab(r'Temperature \(Sensor junction\) \(C\): ([\d.]+)'),
                            'edge_c': grab(r'Temperature \(Sensor edge\) \(C\): ([\d.]+)')})
        except Exception:
            pass
        sampling.wait(2.0)
th = threading.Thread(target=sampler, daemon=True); th.start()

import triton, triton.language as tl
@triton.jit
def fma_loop(p, ITERS: tl.constexpr):
    i = tl.program_id(0)
    x = tl.load(p + i)
    for _ in range(ITERS):
        x = x * 1.0000001 + 0.0000001
    tl.store(p + i, x)

A = torch.randn(4096, 4096, device='cuda', dtype=torch.bfloat16)
B = torch.randn(4096, 4096, device='cuda', dtype=torch.bfloat16)
A8 = torch.randn(4096, 4096, device='cuda').to(torch.float8_e4m3fn)
B8 = torch.randn(4096, 4096, device='cuda').to(torch.float8_e4m3fn).t().contiguous().t()
sa = torch.tensor([0.01], device='cuda'); sb = torch.tensor([0.01], device='cuda')
BIG1 = torch.empty(512 * 1024 * 1024, dtype=torch.uint8, device='cuda')
BIG2 = torch.empty(512 * 1024 * 1024, dtype=torch.uint8, device='cuda')
SMALL = torch.randn(1024 * 1024, device='cuda')

def soak(name, fn, secs=75):
    mark = len(samples)
    end = time.time() + secs
    n = 0
    while time.time() < end:
        fn(); n += 1
    torch.cuda.synchronize()
    seg = samples[mark:]
    res[name] = {'iters': n, 'samples': seg}
    if seg:
        hb(f'{name}: {n} iters; mclk {[s["mclk_mhz"] for s in seg[-4:]]} power {[s["power_w"] for s in seg[-4:]]} junc {[s["junc_c"] for s in seg[-4:]]}')
    time.sleep(20)  # cooldown between arms

soak('fp8_gemm', lambda: torch._scaled_mm(A8, B8, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16))
soak('bf16_gemm', lambda: torch.mm(A, B))
soak('copy', lambda: BIG2.copy_(BIG1))
soak('shader_alu', lambda: fma_loop[(1024 * 1024 // 1024,)](SMALL, 4000), secs=75)
sampling.set()
res['rocprof'] = subprocess.run('which rocprofv3 rocprof 2>/dev/null; ls /opt/rocm/bin | grep -i rocprof',
                                shell=True, capture_output=True, text=True).stdout.strip()
with open(f'{OUT}/why2_w31w32.json', 'w') as fh: json.dump(res, fh, indent=1)
hb('WROTE why2_w31w32.json')
print('DONE')
