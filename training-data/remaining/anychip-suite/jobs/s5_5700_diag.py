import os, sys, traceback
_VENV = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(_VENV):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)] + sys.argv[1:])
try:
    import torch
    print("devices:", torch.cuda.device_count())
    for i in range(torch.cuda.device_count()):
        print(i, torch.cuda.get_device_name(i))
    torch.cuda.set_device(1)
    g = torch.Generator(device='cuda:1').manual_seed(1)
    x = torch.randn(256, 256, device='cuda:1', generator=g)
    print("randn ok", x.dtype)
    print("cast e4m3:", x.to(torch.float8_e4m3fn).dtype)
    y = x.bfloat16() @ x.bfloat16()
    torch.cuda.synchronize()
    print("bf16 mm ok", y.dtype, float(y.float().abs().max()))
except Exception:
    traceback.print_exc()
