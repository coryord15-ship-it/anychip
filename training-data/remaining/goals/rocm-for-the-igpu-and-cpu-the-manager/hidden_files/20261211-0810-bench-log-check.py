#!/usr/bin/env python3
"""Read the MoE-override bench log the retry job left on the
box, check for leftover processes, and verify Q-tip's server
is still healthy."""
import subprocess

def run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return "TIMEOUT"

LOG = "~/joe-link/gap-probe/moe-ovr-bench.log"
print("LOG_SIZE: " + run(f"wc -c {LOG} 2>/dev/null; ls -la {LOG}"), flush=True)
print("LOG_TAIL: " + run(f"tail -c 1500 {LOG}").replace("\n", " | "), flush=True)
print("LEFTOVER: " + run("pgrep -a -f llama-bench | head -3; echo ---; pgrep -a -x llama-server | head -2").replace("\n", " | "), flush=True)
print("HEALTH: " + run("curl -s --max-time 5 http://127.0.0.1:8080/health"), flush=True)
print("DONE_LOGCHECK", flush=True)
