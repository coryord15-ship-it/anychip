#!/usr/bin/env python3
"""One-line state proof: processes, port, GPU memory."""
import subprocess, os

def run(cmd, timeout=30):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return "TIMEOUT"

print("PROCS: [" + run("pgrep -a -f '[l]lama|[g]gml-rpc' | head -5") + "]", flush=True)
print("PORT_8080: [" + run("curl -s --max-time 4 http://127.0.0.1:8080/health") + "]", flush=True)
print("MEM: " + run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[[0-9]\\].*Used' | tr '\\n' ' '")[:240], flush=True)
print("DONE_VERIFY", flush=True)
