#!/usr/bin/env python3
"""Session 5 — #1487/#1709 mechanism check 2: simulate an
all-FP16 data path (X and dequantized W in FP16, FP16 accumulate
via numpy float16 matmul) and compare the EXISTING Vulkan outputs
against it. A collapse from 2.6e-2 to ~1e-3 names the mechanism."""
import json, os, sys
_VENV = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(_VENV):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)] + sys.argv[1:])
import numpy as np
import torch
OUT = os.path.expanduser("~/battery-out")
MM = os.path.join(OUT, "s5", "mm")
res = json.load(open(os.path.join(OUT, 's5_mm.json')))
def dec16(codes):
    return torch.from_numpy(codes.copy()).view(torch.float8_e4m3fn).float().numpy().astype(np.float16)
out = {}
for nm, r in res['per_tensor'].items():
    cname = nm.replace('.', '_')
    codes = np.fromfile(os.path.join(MM, cname + ".codes"), dtype=np.uint8).reshape(r['N'], r['K'])
    X = np.fromfile(os.path.join(MM, cname + ".x"), dtype=np.float32).reshape(32, r['K'])
    W16 = dec16(codes)
    ref16 = (X.astype(np.float16) @ W16.T).astype(np.float64)
    got = np.fromfile(os.path.join(MM, f"{cname}.Vulkan0.out"),
                      dtype=np.float32).reshape(32, r['N']).astype(np.float64)
    rel = float(np.linalg.norm(got - ref16) / np.linalg.norm(ref16))
    out[nm] = {'vulkan_rel_vs_fp16path': rel}
    print(f"{nm}: vulkan vs fp16-path rel = {rel:.2e} (was 2.6e-02 vs exact)", flush=True)
json.dump(out, open(os.path.join(OUT, 's5_mm_mech2.json'), 'w'), indent=1)
print("mech2 complete", flush=True)
