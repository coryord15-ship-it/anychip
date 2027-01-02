#!/usr/bin/env python3
"""One focused trace: what problem does the library actually see
when torch runs the 1024x2048x2048 matmul? Grep the hipblaslt
trace for the heuristic/matmul lines carrying the sizes and the
transpose flags.
"""
import subprocess, os

WORK = "~/joe-link/gap-probe"
VENV = "~/torch1201-venv"

def run(cmd, timeout=700, cwd=WORK, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
        return r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return f"HANG after {timeout}s"

one = ("import torch\n"
       "a = torch.randn(1024, 2048, device='cuda', dtype=torch.float16)\n"
       "b = torch.randn(2048, 2048, device='cuda', dtype=torch.float16)\n"
       "for _ in range(3): c = a @ b\n"
       "torch.cuda.synchronize()\n")
with open(os.path.join(WORK, "torch_one.py"), "w") as f:
    f.write(one)
out = run(f"HIP_VISIBLE_DEVICES=0 timeout 300 {VENV}/bin/python torch_one.py 2>&1 | "
          "grep -iE 'heuristic|matmul\\[' | grep -E '1024|2048' | head -8", 400,
          extra_env={"HIPBLASLT_LOG_MASK": "255", "HIPBLASLT_LOG_LEVEL": "5"})
print("TRACE2", out, flush=True)
out2 = run(f"HIP_VISIBLE_DEVICES=0 timeout 300 {VENV}/bin/python torch_one.py 2>&1 | "
           "grep -iE 'trans' | head -5", 400,
           extra_env={"HIPBLASLT_LOG_MASK": "255", "HIPBLASLT_LOG_LEVEL": "5"})
print("TRACE2B", out2, flush=True)
print("DONE_TORCH_TRACE2", flush=True)
