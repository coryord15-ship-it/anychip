#!/usr/bin/env python3
"""Session 5 — mechanism check 3: Vulkan outputs vs references
whose activations are FP8-quantized with round-toward-zero
(truncated mantissa) instead of RNE. If Vulkan's error collapses
here, its path re-quantizes activations with RZ."""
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
def rz_fp8(x):
    # E4M3FN round-toward-zero: take the RNE code, and where its
    # magnitude overshoots |x|, step one magnitude code toward
    # zero (sign-magnitude format: magnitude = code & 0x7F).
    t = torch.from_numpy(x).to(torch.float8_e4m3fn)
    codes = t.view(torch.uint8).numpy().astype(np.int32)
    d = dec(codes.astype(np.uint8))
    over = np.abs(d) > np.abs(x)
    mag = codes & 0x7F
    mag = np.where(over, np.maximum(mag - 1, 0), mag)
    fixed = ((codes & 0x80) + mag).astype(np.uint8)
    return dec(fixed)
for nm, r in res['per_tensor'].items():
    cname = nm.replace('.', '_')
    codes = np.fromfile(os.path.join(MM, cname + ".codes"), dtype=np.uint8).reshape(r['N'], r['K'])
    X = np.fromfile(os.path.join(MM, cname + ".x"), dtype=np.float32).reshape(32, r['K'])
    W64 = dec(codes)
    ref_rz = rz_fp8(X) @ W64.T
    got = np.fromfile(os.path.join(MM, f"{cname}.Vulkan0.out"),
                      dtype=np.float32).reshape(32, r['N']).astype(np.float64)
    rel = float(np.linalg.norm(got - ref_rz) / np.linalg.norm(ref_rz))
    print(f"{nm}: vulkan vs RZ-activation ref rel = {rel:.2e}", flush=True)
print("mech3 complete", flush=True)
