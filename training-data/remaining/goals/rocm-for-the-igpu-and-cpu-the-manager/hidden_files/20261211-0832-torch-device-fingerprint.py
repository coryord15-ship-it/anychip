#!/usr/bin/env python3
"""Fingerprint torch's devices: for each visibility setting,
print the device name AND total memory (the iGPU's shared
pool ~15.5 GB, 5700 = 8 GB, 9070 = 16 GB tell them apart
when names lie), plus a verified matmul. python -u so a
segfault cannot eat the evidence."""
import subprocess, os

TP = "~/torch1201-venv/bin/python"
CODE = r"""
import torch
print('count', torch.cuda.device_count(), flush=True)
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f'DEV {i}: name={p.name} total_mem_GB={p.total_memory/1e9:.2f}', flush=True)
    a = torch.randn(256, 256, device=f'cuda:{i}')
    b = torch.randn(256, 256, device=f'cuda:{i}')
    c = a @ b
    ref = a.cpu() @ b.cpu()
    print(f'DEV {i} matmul_max_err {float((c.cpu()-ref).abs().max()):.5f}', flush=True)
    del a, b, c
    torch.cuda.empty_cache()
print('ALL_DONE', flush=True)
"""

def run(env_extra, label):
    env = dict(os.environ)
    for k in ["HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HSA_OVERRIDE_GFX_VERSION"]:
        env.pop(k, None)
    env.update(env_extra)
    try:
        p = subprocess.run([TP, "-u", "-c", CODE], capture_output=True, text=True, timeout=240, env=env)
        out = (p.stdout + p.stderr)
        keep = [ln for ln in out.splitlines() if any(k in ln for k in ["count", "DEV", "ALL_DONE", "Error", "error"])]
        print(f"== {label} rc={p.returncode}: " + " | ".join(keep)[:900], flush=True)
    except subprocess.TimeoutExpired:
        print(f"== {label}: TIMEOUT", flush=True)

for v in ["0", "1", "2", "3"]:
    run({"ROCR_VISIBLE_DEVICES": v, "HSA_OVERRIDE_GFX_VERSION": "10.3.0"}, f"ROCR={v}+OVR")
run({"HIP_VISIBLE_DEVICES": "2", "HSA_OVERRIDE_GFX_VERSION": "10.3.0"}, "HIP=2+OVR")
print("QTIP_HEALTH: " + subprocess.run("curl -s --max-time 5 http://127.0.0.1:8080/health",
      shell=True, capture_output=True, text=True).stdout.strip(), flush=True)
print("DONE_FINGERPRINT", flush=True)
