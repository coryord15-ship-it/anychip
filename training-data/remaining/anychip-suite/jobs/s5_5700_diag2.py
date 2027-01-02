import os, sys, traceback
_VENV = os.path.expanduser("~/torch211-venv/bin/python")
if os.environ.get('ROCR_VISIBLE_DEVICES') != '1':
    os.environ['ROCR_VISIBLE_DEVICES'] = '1'
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)] + sys.argv[1:])
try:
    import torch
    print("devices:", torch.cuda.device_count(), flush=True)
    print("name:", torch.cuda.get_device_name(0), flush=True)
    g = torch.Generator(device='cuda:0').manual_seed(1)
    x = torch.randn(256, 256, device='cuda:0', generator=g)
    print("cast e4m3:", x.to(torch.float8_e4m3fn).dtype, flush=True)
    y = x.bfloat16() @ x.bfloat16()
    torch.cuda.synchronize()
    print("bf16 mm ok", y.dtype, float(y.float().abs().max()), flush=True)
    z = x.half() @ x.half()
    torch.cuda.synchronize()
    print("fp16 mm ok", z.dtype, flush=True)
except Exception:
    traceback.print_exc()
