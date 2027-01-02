#!/usr/bin/env python3
"""Stage 1c: the last unseen slice - lines 2405-2445 of
ggml-cuda.cu, where ggml_cuda_mul_mat_id decides between
the fast paths and the host-sorted fallback. The patch
anchor lives here."""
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

rc, out = run(f"sed -n '2405,2445p' {CU}")
print("===== SLICE_2405_2445 =====\n" + out[:2600], flush=True)
rc, out = run(f"grep -n 'ggml_cuda_mul_mat_id_needs_sync\\|use_mmq_few =' {CU} | head -8")
print("===== NEEDS_SYNC_REFS =====\n" + out[:600], flush=True)
print("DONE_READ3", flush=True)
