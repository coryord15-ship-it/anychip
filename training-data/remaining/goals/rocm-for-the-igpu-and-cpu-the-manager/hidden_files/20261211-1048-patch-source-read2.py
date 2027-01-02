#!/usr/bin/env python3
"""Stage 1b: the two code slices still unseen - the head of
ggml_cuda_mul_mat_id_needs_sync + impl (2300-2405) and the
impl's path selection (2440-2545). Tight ranges so nothing
scrolls off."""
import subprocess, os

CU = "~/src/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu"

def run(cmd, timeout=60):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

for label, cmd in [
    ("NEEDS_SYNC_2300_2345", f"sed -n '2300,2345p' {CU}"),
    ("IMPL_HEAD_2345_2405", f"sed -n '2345,2405p' {CU}"),
    ("IMPL_PATHS_2440_2545", f"sed -n '2440,2545p' {CU}"),
]:
    rc, out = run(cmd)
    print(f"===== {label} =====\n" + out[:2600], flush=True)
print("DONE_READ2", flush=True)
