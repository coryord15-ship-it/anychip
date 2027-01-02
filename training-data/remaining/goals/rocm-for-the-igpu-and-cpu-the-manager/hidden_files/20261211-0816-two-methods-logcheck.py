#!/usr/bin/env python3
"""Read the two-methods bench logs from the box and check
Q-tip's health after the job died mid-Vulkan-bench."""
import subprocess

def run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return "TIMEOUT"

W = "~/joe-link/gap-probe"
for name in ["moe-vulkan-igpu.log", "moe-hip-forceblas.log"]:
    print(f"== {name}: " + run(f"wc -c {W}/{name} 2>/dev/null || echo MISSING"), flush=True)
    print(run(f"tail -c 1300 {W}/{name} 2>/dev/null").replace("\n", " | ")[:1300], flush=True)
print("HEALTH: " + run("curl -s --max-time 5 http://127.0.0.1:8080/health"), flush=True)
print("SERVER_PROC: " + run("pgrep -a -x llama-server | head -2").replace("\n", " | "), flush=True)
print("DONE_TM_LOGCHECK", flush=True)
