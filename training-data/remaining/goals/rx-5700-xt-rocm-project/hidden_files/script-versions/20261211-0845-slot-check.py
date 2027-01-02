#!/usr/bin/env python3
"""Cory's chat stopped but GPU compute keeps spiking. What is
the server actually doing right now? Read the slots endpoint
(busy? which task? how far along?) three times over ~20 s,
with GPU use snapshots alongside."""
import subprocess, time

def run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return "TIMEOUT"

for i in range(3):
    print(f"--- sample {i+1} ---", flush=True)
    print("SLOTS: " + run("curl -s --max-time 5 http://127.0.0.1:8080/slots | head -c 700", 30), flush=True)
    print("USE: " + run("rocm-smi --showuse 2>/dev/null | grep -E 'GPU use'", 30).replace("\n", " | "), flush=True)
    if i < 2:
        time.sleep(10)
print("SERVER_LOG_TAIL: " + run("tail -6 ~/joe-link/gap-probe/qwen4-server-hip.log", 30).replace("\n", " | ")[:800], flush=True)
print("DONE_SLOT_CHECK", flush=True)
