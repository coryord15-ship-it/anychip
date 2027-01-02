#!/usr/bin/env python3
"""Why didn't torch move? Trace whether torch's FP16 matmul calls
hipBLASLt at all (HIPBLASLT_LOG_MASK trace), and force
TORCH_BLAS_PREFER_HIPBLASLT=1 with the override on. Decides the
honest wording of the end-to-end claim.
"""
import subprocess, os

WORK = "~/joe-link/gap-probe"
SIDE = "~/hipblaslt-override/library"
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

base = f"HIP_VISIBLE_DEVICES=0 timeout 600 {VENV}/bin/python torch_test.py 2>&1"
print("TRACE_STOCK", run(base + " | grep -icE 'hipblaslt' ", 700,
                        extra_env={"HIPBLASLT_LOG_MASK": "255", "HIPBLASLT_LOG_LEVEL": "5"}), flush=True)
print("TRACE_SAMPLE", run(base + " | grep -iE 'hipblaslt' | head -3", 700,
                          extra_env={"HIPBLASLT_LOG_MASK": "255", "HIPBLASLT_LOG_LEVEL": "5"}), flush=True)
print("FORCED_OVERRIDE", run(base + " | grep -E 'MATMUL'", 700,
                             extra_env={"TORCH_BLAS_PREFER_HIPBLASLT": "1",
                                        "HIPBLASLT_TENSILE_LIBPATH": SIDE}), flush=True)
print("FORCED_STOCK", run(base + " | grep -E 'MATMUL'", 700,
                          extra_env={"TORCH_BLAS_PREFER_HIPBLASLT": "1"}), flush=True)
print("DONE_TORCH_PROBE", flush=True)
