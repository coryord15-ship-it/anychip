import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""WHY W12: isolate the torch-2.11-on-5700 segfault to a single op.
Each op runs in a fresh subprocess on device 1 (RX 5700 XT in this
stack's ROCR order); device 0 matmul is the control. Crash diagnosis
only — no performance measurement of the 5700."""
import subprocess, time, json
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
PY = os.path.expanduser('~/torch211-venv/bin/python')
SNIPPETS = {
    'init': "import torch; print(torch.cuda.get_device_name(1))",
    'alloc_fill': "import torch; x=torch.full((1024,1024),3.0,device='cuda:1'); print(float(x.sum()))",
    'copy_h2d_d2h': "import torch; x=torch.randn(4096,4096); y=x.to('cuda:1'); z=y.cpu(); print(float(z.sum()))",
    'elementwise': "import torch; a=torch.randn(4096,4096,device='cuda:1'); b=torch.randn(4096,4096,device='cuda:1'); c=a+b; torch.cuda.synchronize(); print(float(c.sum()))",
    'matmul_fp32': "import torch; a=torch.randn(512,512,device='cuda:1'); b=torch.randn(512,512,device='cuda:1'); c=a@b; torch.cuda.synchronize(); print(float(c.sum()))",
    'matmul_bf16': "import torch; a=torch.randn(512,512,device='cuda:1',dtype=torch.bfloat16); b=torch.randn(512,512,device='cuda:1',dtype=torch.bfloat16); c=a@b; torch.cuda.synchronize(); print(float(c.float().sum()))",
    'matmul_fp16': "import torch; a=torch.randn(512,512,device='cuda:1',dtype=torch.float16); b=torch.randn(512,512,device='cuda:1',dtype=torch.float16); c=a@b; torch.cuda.synchronize(); print(float(c.float().sum()))",
    'control_dev0_matmul_bf16': "import torch; a=torch.randn(512,512,device='cuda:0',dtype=torch.bfloat16); b=torch.randn(512,512,device='cuda:0',dtype=torch.bfloat16); c=a@b; torch.cuda.synchronize(); print(float(c.float().sum()))",
}
res = {}
for name, code in SNIPPETS.items():
    try:
        r = subprocess.run([PY, '-c', code], capture_output=True, text=True, timeout=180)
        res[name] = {'rc': r.returncode, 'out': (r.stdout + r.stderr).strip()[-200:]}
    except subprocess.TimeoutExpired:
        res[name] = {'rc': 'TIMEOUT', 'out': ''}
    hb(f'{name}: rc={res[name]["rc"]} out=...{res[name]["out"][-80:]}')
with open(os.path.expanduser('~/fp8-2000-run-out/why2_w12.json'), 'w') as fh: json.dump(res, fh, indent=1)
hb('WROTE why2_w12.json')
print('DONE')
