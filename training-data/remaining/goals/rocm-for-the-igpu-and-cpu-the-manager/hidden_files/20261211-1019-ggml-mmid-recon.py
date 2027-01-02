#!/usr/bin/env python3
"""Recon for the manager patch: find how ggml's CUDA/HIP
backend (a) implements MUL_MAT_ID (the grouped expert op)
and (b) decides op support - the two places the iGPU expert
seat died this morning. Print the load-bearing code so the
patch can be written against the real source."""
import subprocess, os

SRC = "~/src/llama.cpp/ggml/src"

def run(cmd, timeout=120):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

queries = [
    ("FILES_MMID", "grep -rln 'mul_mat_id\\|MUL_MAT_ID' " + SRC + "/ggml-cuda/ | head -20"),
    ("SUPPORTS_OP", "grep -rn 'MUL_MAT_ID' " + SRC + "/ggml-cuda/ggml-cuda.cu | head -30"),
    ("MMID_IMPL_FILES", "grep -rn 'ggml_cuda_mul_mat_id' " + SRC + "/ggml-cuda/*.cu " + SRC + "/ggml-cuda/*.h 2>/dev/null | head -20"),
    ("FWD_DECL", "grep -rn 'mul_mat_id' " + SRC + "/ggml-cuda/ggml-cuda/common.h 2>/dev/null | head; grep -rn 'mul_mat_id' " + SRC + "/ggml-cuda/*.h 2>/dev/null | head -10"),
    ("SUPPORTS_FN", "grep -n 'supports_op' " + SRC + "/ggml-cuda/ggml-cuda.cu | head -5"),
]
for label, cmd in queries:
    rc, out = run(cmd, 60)
    print(f"== {label} rc={rc}:\n" + out[:1500], flush=True)
print("DONE_RECON", flush=True)
