import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""WHY W22 addendum: which solution does TORCH's _scaled_mm select
at the whole / split-N / split-M shapes? HIPBLASLT_LOG_MASK=32
heuristic log captured per shape in a fresh subprocess."""
import subprocess, time, json, re
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
PY = os.path.expanduser('~/torch211-venv/bin/python')
CODE = """
import torch, sys
M, N = int(sys.argv[1]), int(sys.argv[2])
a = (torch.randn(M, 4096, device='cuda') * 0.5).to(torch.float8_e4m3fn)
b = (torch.randn(N, 4096, device='cuda') * 0.5).to(torch.float8_e4m3fn)
sa = torch.tensor([0.01], device='cuda'); sb = torch.tensor([0.01], device='cuda')
for _ in range(3):
    c = torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32)
torch.cuda.synchronize()
import time
t0 = time.perf_counter()
for _ in range(50):
    c = torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32)
torch.cuda.synchronize()
print('MS_PER_CALL', (time.perf_counter() - t0) / 50 * 1000)
"""
res = {}
for (M, N, tag) in [(2048, 2048, 'whole'), (2048, 1024, 'splitN_half'), (1024, 2048, 'splitM_half')]:
    env = dict(os.environ); env['HIPBLASLT_LOG_MASK'] = '32'; env['TENSILE_AUTO_GSU_ALGO'] = '1'
    r = subprocess.run([PY, '-c', CODE, str(M), str(N)], capture_output=True, text=True, env=env, timeout=300)
    txt = r.stdout + r.stderr
    algos = re.findall(r'index is: (\d+)', txt)
    ms = re.search(r'MS_PER_CALL ([\d.]+)', txt)
    res[tag] = {'algos_seen': algos[:6], 'ms_per_call': float(ms.group(1)) if ms else None, 'rc': r.returncode}
    hb(f"{tag}: algos {algos[:4]} ms/call {res[tag]['ms_per_call']}")
with open(os.path.expanduser('~/fp8-2000-run-out/why2_w22b.json'), 'w') as fh: json.dump(res, fh, indent=1)
hb('WROTE why2_w22b.json')
print('DONE')
