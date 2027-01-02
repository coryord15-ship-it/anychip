#!/usr/bin/env python3
"""Stage 1 of the engine patch: read the exact code the
patch will touch - ggml_cuda_mul_mat_id and its sync
fallback, the supports_op MUL_MAT_ID cases, and how the
backend identifies the device arch (so the fallback can be
gated to the iGPU only)."""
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

sections = [
    ("MMID_SYNC_AND_IMPL_2290_2420", f"sed -n '2290,2420p' {CU}"),
    ("SUPPORTS_4240_4310", f"sed -n '4240,4310p' {CU}"),
    ("SUPPORTS_4720_4770", f"sed -n '4720,4770p' {CU}"),
    ("ARCH_IDS", f"grep -n 'GGML_CUDA_CC_GFX\\|cc ==\\|cc =' {CU} | head -25"),
    ("ENV_GETENV", f"grep -n 'getenv' {CU} | head -10"),
]
for label, cmd in sections:
    rc, out = run(cmd)
    print(f"===== {label} rc={rc} =====\n" + out[:3400], flush=True)
print("DONE_SOURCE_READ", flush=True)
