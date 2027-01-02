#!/usr/bin/env python3
"""Two audits. (1) Cory's: what's sitting in system RAM -
free, top RSS processes, any D-state (unkillable) processes.
(2) The canary crash: pull the decisive lines out of the
bench logs, skipping the rocBLAS Tensile filename spam."""
import subprocess, os

WORK = "~/joe-link/gap-probe"

def run(cmd, timeout=60):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

print("FREE: " + run("free -g | head -3 | tr '\\n' ' '", 30)[1], flush=True)
print("TOP_RSS:\n" + run("ps -eo pid,stat,rss,comm --sort=-rss | head -12", 30)[1], flush=True)
print("D_STATE: [" + run("ps -eo pid,stat,comm | awk '$2 ~ /^D/' | head -8", 30)[1] + "]", flush=True)
for name in ["mgr-canary.log", "mgr-control.log"]:
    path = os.path.join(WORK, name)
    rc, out = run(f"grep -aiE 'assert|error|fail|abort|core|ggml_cuda|unsupported|not supported' {path} | grep -v TensileLibrary | head -14", 30)
    print(f"===== {name} =====\n" + out[:1800], flush=True)
print("DONE_AUDIT", flush=True)
