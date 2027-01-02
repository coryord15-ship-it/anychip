#!/usr/bin/env python3
"""Session 5 — #1487/#1709 mechanism check on existing harness
outputs: recompute errors against a reference whose ACTIVATIONS
are FP8-quantized first. If the Vulkan lane's error collapses,
its mul_mat quantizes activations to FP8 (FP8xFP8); if ROCm's
error grows, ROCm keeps activations wide."""
import json, os, sys
_VENV = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(_VENV):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)] + sys.argv[1:])
import numpy as np
import torch
OUT = os.path.expanduser("~/battery-out")
MM = os.path.join(OUT, "s5", "mm")
res = json.load(open(os.path.join(OUT, 's5_mm.json')))
def dec(codes):
    return torch.from_numpy(codes.copy()).view(torch.float8_e4m3fn).float().numpy().astype(np.float64)
out = {}
for nm, r in res['per_tensor'].items():
    cname = nm.replace('.', '_')
    codes = np.fromfile(os.path.join(MM, cname + ".codes"), dtype=np.uint8).reshape(r['N'], r['K'])
    X = np.fromfile(os.path.join(MM, cname + ".x"), dtype=np.float32).reshape(32, r['K'])
    W64 = dec(codes)
    Xq = dec(torch.from_numpy(X).to(torch.float8_e4m3fn).view(torch.uint8).numpy())
    ref_q = Xq @ W64.T
    row = {}
    for dev in ("ROCm0", "Vulkan0", "CPU"):
        got = np.fromfile(os.path.join(MM, f"{cname}.{dev}.out"),
                          dtype=np.float32).reshape(32, r['N']).astype(np.float64)
        row[dev] = {'rel_l2_vs_fp8x': float(np.linalg.norm(got - ref_q) / np.linalg.norm(ref_q)),
                    'max_abs_vs_fp8x': float(np.abs(got - ref_q).max())}
    out[nm] = row
    print(nm, {d: f"{row[d]['rel_l2_vs_fp8x']:.2e}" for d in row}, flush=True)
json.dump(out, open(os.path.join(OUT, 's5_mm_mech.json'), 'w'), indent=1)
print("mech complete", flush=True)
