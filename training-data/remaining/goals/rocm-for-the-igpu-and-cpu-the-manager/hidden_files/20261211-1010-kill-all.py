#!/usr/bin/env python3
"""Cory's order: kill all tasks, all models. Kill every
llama/ggml process on the box, then verify: no processes
left, every GPU back at baseline, port 8080 closed."""
import subprocess, time, os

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

# One pkill per call - a chained shell can kill itself.
run("pkill -9 -x llama-server")
run("pkill -9 -x ggml-rpc-server")
run("pkill -9 -f llama-bench")
run("pkill -9 -x llama-cli")
time.sleep(4)
procs = run("pgrep -a -f '[l]lama|[g]gml-rpc' | head -8", 30)[1]
print("PROCS_LEFT: [" + procs + "]", flush=True)
print(f"GPU_MEM gpu0_9070={gpu_used(0)} gpu1_5700={gpu_used(1)} gpu2_igpu={gpu_used(2)}", flush=True)
print("PORT_8080: " + run("curl -s --max-time 4 http://127.0.0.1:8080/health", 30)[1], flush=True)
print("DONE_KILL_ALL", flush=True)
