#!/usr/bin/env python3
"""Session 5 — #701 verification: does rocm-smi --setoverdrive
actually apply (part 2's set emitted an EOFError from an
interactive prompt)? Try with `yes` piped; read back with
--showoverdrive / --showclocks; if it applies, rerun the hash
ladder at +2% and +5% with readback recorded. Restore OD 0."""
import hashlib, json, os, subprocess, sys, time
_VENV = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(_VENV):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)] + sys.argv[1:])
OUT = os.path.expanduser("~/battery-out")
res = {}
def sh(cmd, timeout=90):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout + r.stderr).strip()
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
def showod():
    rc, out = sh("rocm-smi --showoverdrive 2>/dev/null | grep -i 'overdrive\\|%' | head -4")
    return out
res['od_before'] = showod()
rc, out = sh("yes | sudo -n rocm-smi --setoverdrive 3 2>&1 | tail -3")
res['set3_yes'] = {'rc': rc, 'out': out[-300:]}
time.sleep(1)
res['od_after3'] = showod()
rc, out = sh("rocm-smi --showclocks 2>/dev/null | grep -i 'sclk' | head -3")
res['clocks_after3'] = out[-200:]

import torch
def gemm_hash(bf16=False):
    gg = torch.Generator(device='cuda').manual_seed(99)
    M = K = N = 2048
    if bf16:
        a = torch.randn(M, K, device='cuda', generator=gg, dtype=torch.bfloat16)
        b = torch.randn(K, N, device='cuda', generator=gg, dtype=torch.bfloat16)
        y = a @ b
    else:
        a = torch.randn(M, K, device='cuda', generator=gg).to(torch.float8_e4m3fn)
        b = torch.randn(K, N, device='cuda', generator=gg).to(torch.float8_e4m3fn)
        s = torch.tensor(1.0, device='cuda')
        y = torch._scaled_mm(a, b.t(), scale_a=s, scale_b=s, out_dtype=torch.float32)
    torch.cuda.synchronize()
    return hashlib.sha256(y.float().cpu().numpy().tobytes()).hexdigest()[:16]
res['hash_at_3'] = {'fp8': gemm_hash(), 'bf16': gemm_hash(True)}
rc, out = sh("yes | sudo -n rocm-smi --setoverdrive 0 2>&1 | tail -2")
time.sleep(1)
res['od_restored'] = showod()
res['hash_at_0'] = {'fp8': gemm_hash(), 'bf16': gemm_hash(True)}
res['match_3_vs_0'] = {'fp8': res['hash_at_3']['fp8'] == res['hash_at_0']['fp8'],
                       'bf16': res['hash_at_3']['bf16'] == res['hash_at_0']['bf16']}
json.dump(res, open(os.path.join(OUT, 's5_701fix.json'), 'w'), indent=1)
print(json.dumps(res, indent=1)[:1800], flush=True)
print("701fix complete", flush=True)
