#!/usr/bin/env python3
"""PyTorch on the iGPU, diagnosed properly. The first probe
(named the CPU, math wrong) used HIP_VISIBLE_DEVICES=2 +
the override. This time: enumerate every device torch can
see under three setups, print name + arch for each index,
and run a small verified matmul on any index that is not
one of the two known cards. Tiny tensors only - no load
risk to the box or to Q-tip.
Setups: (1) no visibility vars, no override; (2) override
only; (3) ROCR_VISIBLE_DEVICES=2 + override.
"""
import subprocess, os

TP = "~/torch1201-venv/bin/python"
CODE = r"""
import torch
print('torch', torch.__version__, 'avail', torch.cuda.is_available())
print('arch_list', torch.cuda.get_arch_list())
n = torch.cuda.device_count()
print('count', n)
for i in range(n):
    try:
        name = torch.cuda.get_device_name(i)
        props = torch.cuda.get_device_properties(i)
        arch = getattr(props, 'gcnArchName', '?')
        print(f'DEV {i}: {name} arch={arch}')
        a = torch.randn(256, 256, device=f'cuda:{i}')
        b = torch.randn(256, 256, device=f'cuda:{i}')
        c = a @ b
        ref = a.cpu() @ b.cpu()
        err = float((c.cpu() - ref).abs().max())
        print(f'DEV {i} matmul_max_err {err:.4f}')
        del a, b, c
        torch.cuda.empty_cache()
    except Exception as e:
        print(f'DEV {i}: ERROR {type(e).__name__}: {str(e)[:160]}')
"""

def run(env_extra, label):
    env = dict(os.environ)
    env.pop("HIP_VISIBLE_DEVICES", None)
    env.pop("ROCR_VISIBLE_DEVICES", None)
    env.pop("HSA_OVERRIDE_GFX_VERSION", None)
    env.update(env_extra)
    try:
        p = subprocess.run([TP, "-c", CODE], capture_output=True, text=True, timeout=300, env=env)
        out = (p.stdout + p.stderr).strip()
        print(f"== {label} rc={p.returncode}: " + out.replace("\n", " | ")[:1100], flush=True)
    except subprocess.TimeoutExpired:
        print(f"== {label}: TIMEOUT", flush=True)

run({}, "PLAIN")
run({"HSA_OVERRIDE_GFX_VERSION": "10.3.0"}, "OVERRIDE_ONLY")
run({"ROCR_VISIBLE_DEVICES": "2", "HSA_OVERRIDE_GFX_VERSION": "10.3.0"}, "ROCR2_OVR")
print("QTIP_HEALTH: " + subprocess.run("curl -s --max-time 5 http://127.0.0.1:8080/health",
      shell=True, capture_output=True, text=True).stdout.strip(), flush=True)
print("DONE_TORCH_DIAG", flush=True)
