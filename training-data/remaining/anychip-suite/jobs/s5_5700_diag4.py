import os, sys
_VENV = os.path.expanduser("~/torch211-venv/bin/python")
if os.environ.get('ROCR_VISIBLE_DEVICES') != '1':
    os.environ['ROCR_VISIBLE_DEVICES'] = '1'
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)] + sys.argv[1:])
import torch
print("arch list:", torch.cuda.get_arch_list(), flush=True)
print("rocblas install exists:", os.path.exists(os.path.expanduser("~/rocblas-gfx1010-install")), flush=True)
print("hipblaslt install exists:", os.path.exists(os.path.expanduser("~/hipblaslt-gfx1010-install")), flush=True)
print("step ones", flush=True)
x = torch.ones(64, 64, device='cuda:0')
torch.cuda.synchronize()
print("step add", flush=True)
y = x + x
torch.cuda.synchronize()
print("add ok", float(y.max()), flush=True)
print("step mm fp32", flush=True)
z = x @ x
torch.cuda.synchronize()
print("mm ok", float(z.max()), flush=True)
