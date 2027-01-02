import os, sys
_VENV = os.path.expanduser("~/torch211-venv/bin/python")
if os.environ.get('ROCR_VISIBLE_DEVICES') != '1':
    os.environ['ROCR_VISIBLE_DEVICES'] = '1'
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)] + sys.argv[1:])
import torch
torch.manual_seed(1)
print("step1 randn plain", flush=True)
x = torch.randn(256, 256, device='cuda:0')
torch.cuda.synchronize()
print("step2 ok", float(x.abs().max()), flush=True)
print("step3 generator", flush=True)
g = torch.Generator(device='cuda:0').manual_seed(1)
y = torch.randn(256, 256, device='cuda:0', generator=g)
torch.cuda.synchronize()
print("step4 ok", flush=True)
print("step5 cast e4m3", flush=True)
z = x.to(torch.float8_e4m3fn)
torch.cuda.synchronize()
print("step6 ok", z.dtype, flush=True)
print("step7 bf16 mm", flush=True)
w = x.bfloat16() @ x.bfloat16()
torch.cuda.synchronize()
print("step8 ok", flush=True)
