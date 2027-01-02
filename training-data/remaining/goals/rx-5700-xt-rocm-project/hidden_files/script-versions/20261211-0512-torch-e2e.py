#!/usr/bin/env python3
"""The real end-to-end: PyTorch FP16 matmul — the workload class
that actually runs on hipBLASLt. Install a stock ROCm torch wheel
into a venv (background, heartbeats), then time FP16 matmuls at
two fixed shapes and the healthy control, stock vs override env.
"""
import subprocess, os, time

WORK = "~/joe-link/gap-probe"
SIDE = "~/hipblaslt-override/library"
VENV = "~/torch1201-venv"

def run(cmd, timeout=300, cwd=WORK, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
        return r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return f"HANG after {timeout}s"

log = os.path.join(WORK, "torch-install.log")
if not os.path.exists(VENV + "/bin/python"):
    print(run(f"python3 -m venv {VENV} && {VENV}/bin/pip --version", 300), flush=True)
    run(f"rm -f {log} {log}.done; nohup sh -c 'for idx in rocm7.2 rocm7.1 rocm7.0 rocm6.4; do "
        f"{VENV}/bin/pip install torch --index-url https://download.pytorch.org/whl/$idx >> {log} 2>&1 && break; done; "
        f"touch {log}.done' > /dev/null 2>&1 & echo bg", 60)
    deadline = time.time() + 3000
    while time.time() < deadline and not os.path.exists(log + ".done"):
        time.sleep(45)
        print("HEARTBEAT torch-install", run(f"tail -1 {log} 2>/dev/null", 60).strip()[:100], flush=True)
    print("install finished", flush=True)

test = r'''
import torch, time
print("torch", torch.__version__, "device", torch.cuda.get_device_name(0))
def bench(M, N, K):
    a = torch.randn(M, K, device="cuda", dtype=torch.float16)
    b = torch.randn(K, N, device="cuda", dtype=torch.float16)
    for _ in range(20):
        c = a @ b
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(200):
        c = a @ b
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / 200
    print(f"MATMUL M={M} N={N} K={K} TF={2*M*N*K/dt/1e12:.2f}")
bench(1024, 2048, 2048)
bench(640, 2048, 2048)
bench(2048, 4096, 4096)
'''
with open(os.path.join(WORK, "torch_test.py"), "w") as f:
    f.write(test)
print("TORCH_STOCK", run(f"HIP_VISIBLE_DEVICES=0 timeout 600 {VENV}/bin/python torch_test.py 2>&1 | grep -E 'torch|MATMUL|Error|error' | head -6", 700), flush=True)
print("TORCH_OVERRIDE", run(f"HIP_VISIBLE_DEVICES=0 timeout 600 {VENV}/bin/python torch_test.py 2>&1 | grep -E 'torch|MATMUL|Error|error' | head -6", 700,
                            extra_env={"HIPBLASLT_TENSILE_LIBPATH": SIDE}), flush=True)
print("DONE_TORCH_E2E", flush=True)
