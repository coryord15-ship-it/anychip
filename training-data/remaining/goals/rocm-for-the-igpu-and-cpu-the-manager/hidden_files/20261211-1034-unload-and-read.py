#!/usr/bin/env python3
"""Cory's order: pull Qwen4 off Q-tip so nothing interferes
with the patch tests. Kill the server, verify the 9070
drained and port 8080 closed. Then print the two source
sections the first read scrolled past (the mul_mat_id
implementation and the supports_op MUL_MAT_ID case)."""
import subprocess, time, os

CU = "~/src/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu"

def run(cmd, timeout=60):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

def gpu_used(idx):
    rc, out = run(f"rocm-smi --showmeminfo vram 2>/dev/null | sed -n 's/.*GPU\\[{idx}\\].*Used Memory.*: \\([0-9]*\\).*/\\1/p' | head -1", 30)
    try:
        return int(out)
    except Exception:
        return -1

run("pkill -9 -x llama-server")
run("pkill -9 -x ggml-rpc-server")
for i in range(8):
    time.sleep(3)
    u0 = gpu_used(0)
    print(f"DRAIN_POLL {i}: gpu0_9070={u0}", flush=True)
    if 0 <= u0 < 1_500_000_000:
        break
print("PORT_8080: [" + run("curl -s --max-time 4 http://127.0.0.1:8080/health", 30)[1] + "]", flush=True)
print(f"ALL_MEM gpu0={gpu_used(0)} gpu1={gpu_used(1)} gpu2={gpu_used(2)}", flush=True)

for label, cmd in [
    ("MMID_IMPL_2341_2440", f"sed -n '2341,2440p' {CU}"),
    ("SUPPORTS_4250_4300", f"sed -n '4250,4300p' {CU}"),
]:
    rc, out = run(cmd)
    print(f"===== {label} =====\n" + out[:3300], flush=True)
print("DONE_UNLOAD_READ", flush=True)
