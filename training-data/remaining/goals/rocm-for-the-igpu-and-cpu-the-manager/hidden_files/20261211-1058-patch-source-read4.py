#!/usr/bin/env python3
"""Stage 1d (last): needs_sync body (2304-2342) and the
fusion branch + fast-path entries (2360-2402). These are
the patch's exact anchors."""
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
    ("NEEDS_SYNC_BODY_2304_2342", f"sed -n '2304,2342p' {CU}"),
    ("FUSION_AND_PATHS_2360_2402", f"sed -n '2360,2402p' {CU}"),
]:
    rc, out = run(cmd)
    print(f"===== {label} =====\n" + out[:2500], flush=True)
print("DONE_READ4", flush=True)
